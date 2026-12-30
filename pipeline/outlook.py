"""Build the player outlook page: data/outlook.html (opens straight in a browser).

Run: python outlook.py   (after project.py and salary.py)
"""
import json
import zipfile

import numpy as np
import openpyxl
import pandas as pd
from sklearn.neighbors import NearestNeighbors

import arbitration
import deferrals
import project as pj
import salary
import service

LENGTHS = range(1, 9)


def healthy(s, tables, last, ids):
    """Average WAR of the 50 comparisons in seasons where they stayed on the field."""
    played = s.set_index(["id", "season"])
    out = {}
    for kind, d in tables.items():
        train, test = d[d.season + 5 <= last], d[(d.season == last) & d.id.isin(ids)]
        xtr, xte = pj.scaled(train, test, kind)
        idx = NearestNeighbors(n_neighbors=pj.K).fit(xtr).kneighbors(xte, return_distance=False)
        after = []
        for h in pj.HORIZONS:
            key = pd.MultiIndex.from_arrays([train.id, train.season + h])
            g, ip = (played[c].reindex(key).fillna(0).to_numpy() for c in ("g", "ip"))
            if kind == "hitter":
                full = g >= 130
            else:  # starters by innings, relievers by appearances
                full = np.where(train.start_share > 0.5, ip >= 150, g >= 55)
            after.append((train[f"y{h}"].to_numpy(), full))
        for pid, ix in zip(test.id, idx):
            out[pid] = [round(float(y[ix][f[ix]].mean()), 1) if f[ix].sum() >= 5 else None
                        for y, f in after]
    return out


CLUBS = dict(ANA="Angels", ARI="Diamondbacks", ATH="Athletics", ATL="Braves", BAL="Orioles",
             BOS="Red Sox", CHA="White Sox", CHN="Cubs", CIN="Reds", CLE="Guardians", COL="Rockies",
             DET="Tigers", HOU="Astros", KCA="Royals", LAN="Dodgers", MIA="Marlins", MIL="Brewers",
             MIN="Twins", NYA="Yankees", NYN="Mets", OAK="Athletics", PHI="Phillies", PIT="Pirates",
             SDN="Padres", SEA="Mariners", SFN="Giants", STL="Cardinals", SLN="Cardinals", LAA="Angels", TBA="Rays", TEX="Rangers",
             TOR="Blue Jays", WAS="Nationals")


def signed(s, last):
    """Each player's latest free-agent deal, if it still runs past the last season played."""
    wb = openpyxl.load_workbook(pj.ROOT / "data/raw/contracts/fa.xlsx", read_only=True, data_only=True)
    extra = {}
    for year in range(2006, last + 2):
        head = None
        for row in wb[str(year)].iter_rows(values_only=True):
            if head is None:
                if row and row[0] == "Player":
                    head = {" ".join(str(c).split()): i for i, c in enumerate(row) if c}
                continue
            name = row[head["Player"]]
            if isinstance(name, str) and "," in name:
                family, first = name.split(",", 1)
                extra[year, f"{first.strip()} {family.strip()}", row[head["Guarantee"]]] = [
                    row[head[k]] for k in ("Option", "Opt Out", "New Club", "AAV")]
    deals = salary.match(salary.read_contracts(), s).dropna(subset=["id"])
    out = {}
    for d in deals.sort_values("offseason").drop_duplicates("id", keep="last").itertuples():
        end = d.offseason + d.years - 1
        if end <= last:
            continue
        option, out_clause, club, aav = extra[d.offseason, d.player, d.total]
        out[d.id] = {"signed": int(d.offseason), "end": int(end), "years": int(d.years),
                     "left": int(end - last), "total": round(d.total / 1e6, 1),
                     "aav": round(float(aav if isinstance(aav, (int, float)) else d.total / d.years) / 1e6, 1),
                     "club": CLUBS.get(club, club), "option": option,
                     "optout": None if out_clause is None else str(out_clause).removesuffix(".0")}
    return out


def extensions(now, last):
    """Extensions collected by hand from public reports (data/raw/contracts/extensions.csv)."""
    ids = {}
    for me in now.itertuples():
        ids.setdefault(salary.clean(me.name), []).append(me)
    out, missed = {}, []
    for d in pd.read_csv(pj.ROOT / "data/raw/contracts/extensions.csv").itertuples():
        found = ids.get(salary.clean(d.player), [])
        if len(found) > 1:  # same name twice: take the one with the most playing time
            found = [max(found, key=lambda m: m.pa + 4 * m.ip)]
        if not found or d.end <= last:
            missed.append(d.player)
            continue
        out[found[0].id] = {
            "signed": int(d.signed), "end": int(d.end), "years": int(d.years), "left": int(d.end - last),
            "total": float(d.total_m), "aav": round(d.total_m / d.years, 1), "club": d.club,
            "option": None if pd.isna(d.option) else d.option,
            "optout": None if pd.isna(d.optout) else str(d.optout).removesuffix(".0"),
            "extension": True, "estimated": d.estimated == "y", "checked": d.checked == "y",
            "source": None if pd.isna(d.source) else d.source}
    print(f"{len(out)} extensions matched; not matched: {', '.join(missed) or 'none'}")
    return out


def control_years(served, past, projected, pitcher, price, minimum, first, model, index):
    """Each season the club still controls him: status, projected WAR, market value, likely pay."""
    out, war, pay_before = [], list(past), 0
    ahead = [max(w, 0) for w in projected]
    for i in range(6):
        service_then = served + i  # assumes a full season each year
        if service_then >= 6:
            break
        w = ahead[i] if i < len(ahead) else ahead[-1] * 0.85 ** (i - len(ahead) + 1)
        value = minimum + price * w
        if service_then < arbitration.SUPER_TWO:
            status, pay = "Pre-arbitration", minimum
        else:
            status = "Super Two" if service_then < 3 else "Arbitration"
            row = pd.DataFrame([[int(arbitration.arb_year(service_then)), war[-1], sum(war[-3:]),
                                 sum(war), int(pitcher)]], columns=arbitration.FEATURES)
            # Arbitration salaries rarely fall
            pay = max(minimum, float(model.predict(row)[0]) * index, pay_before)
            pay_before = pay
        out.append([first + i, status, round(float(w), 1), round(value / 1e6, 1), round(pay / 1e6, 2)])
        war.append(w)
    return out


def add_cash(deals, names):
    """Money a former club agreed to pay, spread evenly over the seasons it covers."""
    ids = {name: pid for pid, name in names.items()}
    for r in pd.read_csv(pj.ROOT / "data/raw/contracts/cash.csv").itertuples():
        d = deals.get(ids.get(r.player))
        if d is None:
            print(f"cash not matched: {r.player}")
            continue
        d.update(cash_yr=round(r.cash_m / (r.last - r.first + 1), 1), cash=float(r.cash_m),
                 cash_from=r.from_club, cash_read=r.read == "y", cash_source=r.source)


# (group, label, kind of number, which direction is good: 1 higher, -1 lower, 0 neither)
STATS = {
    "hitter": [("Batting", "Walk %", "bb", 1), ("Batting", "Strikeout %", "k", -1),
               ("Batting", "On-base %", "obp", 1), ("Batting", "Isolated power", "iso", 1),
               ("Batting", "Home run %", "hr", 1), ("Running", "Stolen base %", "sb", 1),
               ("Time on field", "Games per season", "g", 1), ("Time on field", "Plate appearances", "pa", 1)],
    "pitcher": [("Pitching", "Strikeout %", "k", 1), ("Pitching", "Walk %", "bb", -1),
                ("Pitching", "Home run %", "hr", -1), ("Pitching", "Runs per 9", "ra9", -1),
                ("Time on field", "Games per season", "g", 1), ("Time on field", "Innings per season", "ip", 1),
                ("Time on field", "Share as starter", "start", 0)],
}


def profiles(s, last, now):
    """Body measurements and rate stats over the last three seasons, with percentiles."""
    with zipfile.ZipFile(pj.ROOT / "data/raw/biodata.zip") as z:
        bio = pd.read_csv(z.open("biofile0.csv"), low_memory=False,
                          usecols=["id", "bats", "throws", "height", "weight"]).set_index("id")
    recent = s[s.id.isin(now.id) & (s.season > last - 3)].copy()
    weight = (recent.season - last + 3).map({3: 5, 2: 4, 1: 3})
    counts = ["war", "g", "pa", "ip", "b_w", "b_k", "b_hbp", "b_h", "b_d", "b_t", "b_hr", "b_sb",
              "p_k", "p_w", "p_hr", "p_r", "p_gs"]
    total = recent[counts].mul(weight, axis=0).groupby(recent.id).sum()
    seasons = weight.groupby(recent.id).sum()
    pa, bf, ip = total.pa.clip(lower=1), (total.ip * 4.3).clip(lower=1), total.ip.clip(lower=1)
    ab = (total.pa - total.b_w - total.b_hbp).clip(lower=1)
    kind = now.set_index("id")["type"]
    rows = {
        "hitter": pd.DataFrame({
            "bb": total.b_w / pa, "k": total.b_k / pa, "obp": (total.b_h + total.b_w + total.b_hbp) / pa,
            "iso": (total.b_d + 2 * total.b_t + 3 * total.b_hr) / ab, "hr": total.b_hr / pa,
            "sb": total.b_sb / pa, "g": total.g / seasons, "pa": total.pa / seasons}),
        "pitcher": pd.DataFrame({
            "k": total.p_k / bf, "bb": total.p_w / bf, "hr": total.p_hr / bf, "ra9": total.p_r / ip * 9,
            "g": total.g / seasons, "ip": total.ip / seasons,
            "start": (total.p_gs * 5.5 / ip).clip(0, 1)}),
    }

    def show(key, v):
        if key in ("g", "pa", "ip"):
            return f"{v:.0f}"
        if key == "ra9":
            return f"{v:.2f}"
        if key in ("obp", "iso"):
            return f"{v:.3f}".lstrip("0")
        return f"{v * 100:.1f}%"

    body = bio.reindex(now.id)
    body_pct = body[["height", "weight"]].rank(pct=True) * 100
    out = {}
    for name, table in rows.items():
        table = table[table.index.map(kind) == name]
        pct = table.rank(pct=True) * 100
        for pid in table.index:
            b = body.loc[pid]
            stats = []
            if pd.notna(b.height):
                stats.append(["Vitals", "Height", f"{int(b.height // 12)}' {int(b.height % 12)}\"",
                              round(float(body_pct.height[pid])), 0])
            if pd.notna(b.weight):
                stats.append(["Vitals", "Weight", f"{b.weight:.0f}", round(float(body_pct.weight[pid])), 0])
            stats += [[group, label, show(key, table.at[pid, key]), round(float(pct.at[pid, key])), good]
                      for group, label, key, good in STATS[name]]
            out[pid] = {"stats": stats, "bats": None if pd.isna(b.bats) else b.bats,
                        "throws": None if pd.isna(b.throws) else b.throws}
    return out


def careers(s, tables, last, comps):
    """For each listed comparison: how alike (0-100) and his WAR from 3 seasons before to 5 after."""
    war = dict(zip(zip(s.id, s.season), s.war))
    who = dict(zip(zip(s.name, s.season), s.id))
    kind = dict(zip(s.id[s.season == last], s["type"][s.season == last]))
    typical = {}
    rng = np.random.default_rng(0)
    for name, d in tables.items():  # distance between two players picked at random
        x, _ = pj.scaled(d[d.season + 5 <= last], d[d.season == last], name)
        a, b = rng.integers(len(x), size=(2, 20000))
        typical[name] = float(np.median(np.linalg.norm(x[a] - x[b], axis=1)))
    out = {}
    for c in comps.itertuples():
        year, other = int(c.comp_season), who.get((c.comp, c.comp_season))
        line = [[k, round(float(war[other, year + k]), 1)] for k in (-3, -2, -1) if (other, year + k) in war]
        line += [[0, round(float(c.comp_war), 1)]]
        line += [[h, round(float(getattr(c, f"y{h}")), 1)] for h in pj.HORIZONS]
        alike = max(0, min(100, round(100 * (1 - c.distance / typical[kind[c.id]]))))
        out.setdefault(c.id, []).append([alike, line])
    return out


def similar(s, tables, last, ids, n=20):
    """What the 20 closest earlier players averaged in games and WAR per full season."""
    games = dict(zip(zip(s.id, s.season), s.g))
    rate = dict(zip(zip(s.id, s.season), s.rate1))
    out = {}
    for kind, d in tables.items():
        train, test = d[d.season + 5 <= last], d[(d.season == last) & d.id.isin(ids)]
        xtr, xte = pj.scaled(train, test, kind)
        idx = NearestNeighbors(n_neighbors=n * 4).fit(xtr).kneighbors(xte, return_distance=False)
        who, when, age = train.id.to_numpy(), train.season.to_numpy(), dict(zip(test.id, test.age))
        for pid, ix in zip(test.id, idx):
            seen = {}
            for i in ix:
                if who[i] != pid and len(seen) < n:
                    seen.setdefault(who[i], int(when[i]))
            line = {1: [], 2: []}
            for h in pj.HORIZONS:
                # a player who did not appear counts as 0 games; quality uses those who played
                line[1].append([int(age[pid]) + h, round(float(np.mean(
                    [games.get((i, y + h), 0) for i, y in seen.items()])))])
                played = [rate[i, y + h] for i, y in seen.items() if (i, y + h) in rate]
                if played:
                    line[2].append([int(age[pid]) + h, round(float(np.mean(played)), 1)])
            out[pid] = line
    return out


def mlb_ids():
    """Retrosheet id to MLB id, from the Chadwick register if it has been downloaded."""
    files = sorted((pj.ROOT / "data/raw/register").glob("people*.csv"))
    out = {}
    for path in files:
        d = pd.read_csv(path, usecols=["key_retro", "key_mlbam"]).dropna()
        out.update(zip(d.key_retro, d.key_mlbam.astype(int)))
    return out


def photos():
    """MLB id to Wikimedia Commons photo and credit, if photos.py has been run."""
    path = pj.ROOT / "data/raw/photos.csv"
    if not path.exists():
        return {}
    return {int(r.mlbam): [r.url, r.artist, r.license, r.page]
            for r in pd.read_csv(path).itertuples()}


def clubs_now(last, names, deals):
    """Each player's club today: the last one he played a game for, then any later
    trade listed in moves.csv, then a contract signed this offseason."""
    seen = []
    with zipfile.ZipFile(pj.OUT.parent / "raw" / "batting.zip") as z, z.open("batting.csv") as file:
        for part in pd.read_csv(file, usecols=["id", "team", "date", "gametype"], chunksize=500_000):
            seen.append(part[(part.date >= last * 10000) & (part.gametype == "regular")])
    games = pd.concat(seen).sort_values("date", kind="stable").drop_duplicates("id", keep="last")
    team = dict(zip(games.id, games.team))
    code = {name: key for key, name in CLUBS.items()}
    code["Athletics"] = "ATH"  # not the old OAK code
    ids = {name: pid for pid, name in names.items()}
    moves = pd.read_csv(pj.OUT.parent / "raw" / "contracts" / "moves.csv").sort_values("date")
    missed = []
    for m in moves.itertuples():
        pid = ids.get(m.player)
        # the old club has to agree, so a namesake is not moved. In-season trades may
        # already show in the game logs, or not at all if the player never appeared.
        if pid and team.get(pid) in (code[m.from_club], code[m.to_club]):
            team[pid] = code[m.to_club]
        else:
            missed.append(m.player)
    for pid, deal in deals.items():
        # also the club for a signed player with no games last season
        if (deal["signed"] > last or pid not in team) and deal.get("club") in code:
            team[pid] = code[deal["club"]]
    print(f"{len(moves) - len(missed)} trades applied; not matched: {', '.join(missed)}")
    return team


def main():
    s = pj.season_table()
    tables = {k: pj.features(s, k) for k in pj.FEATURES}
    last = int(s.season.max())
    now = s[s.season == last]
    ids = set(now.id)
    proj = pd.read_csv(pj.OUT / "projections.csv").sort_values(["id", "h"])
    comps = pd.read_csv(pj.OUT / "comps.csv")
    # What the model would have said 1-3 seasons ago: seasons since played, then ahead
    past = pd.read_csv(pj.OUT / "backtest.csv", usecols=["id", "season", "h", "blend"])
    past = past[past.season + past.h <= last].assign(lag=lambda x: last - x.season)
    past = past[past.lag.between(1, 3)]
    ahead = pd.read_csv(pj.OUT / "lag_projections.csv")
    views = {}
    for (pid, lag), g in pd.concat([past.assign(target=past.season + past.h),
                                    ahead.assign(target=last + ahead.h - ahead.lag)]).groupby(["id", "lag"]):
        views.setdefault(pid, []).append(
            [int(lag), [[int(t - last), round(float(v), 1)] for t, v in sorted(zip(g.target, g.blend))]])
    fit = healthy(s, tables, last, ids)
    stints_served = service.season_service()
    served = stints_served.groupby("id").service.sum().to_dict()
    arb_model = arbitration.fit(arbitration.sample())
    arb_index = float(arbitration.market_index()[last + 1])
    deals = signed(s, last)
    for pid, ext in extensions(now, last).items():
        if pid not in deals or ext["signed"] >= deals[pid]["signed"]:
            deals[pid] = ext
    deferrals.apply(deals, dict(zip(now.id, now.name)))
    add_cash(deals, dict(zip(now.id, now.name)))
    team = clubs_now(last, dict(zip(now.id, now.name)), deals)
    paths = salary.comp_paths(s, tables, last, ids)
    usual = {r["id"]: r for r in salary.quotes(s, tables, ids)}
    by_length = {n: {r["id"]: r for r in salary.quotes(s, tables, ids, n)} for n in LENGTHS}

    photo = mlb_ids()
    pictures = photos()
    near = similar(s, tables, last, ids)
    about = profiles(s[~s.standin], last, now)
    similar_to = careers(s, tables, last, comps)
    history = {i: g for i, g in s[s.id.isin(ids) & ~s.standin].groupby("id")}
    proj_by = dict(tuple(proj.groupby("id")))
    comps_by = dict(tuple(comps.groupby("id")))
    r1 = lambda v: round(float(v), 1)
    money = lambda q: [round(q[k] / 1e6, 1) for k in ("value", "low", "high", "market", "p10", "median", "p90")]
    players = []
    for me in now.itertuples():
        p, y = proj_by[me.id], paths[me.id]
        players.append({
            "views": views.get(me.id, []),
            "mlbam": photo.get(me.id), "photo": pictures.get(photo.get(me.id)), "about": about[me.id], "similar": near[me.id], "alike": similar_to[me.id],
            "healthy": fit[me.id], "games": [0 if me.standin else int(round(me.g1)), int(round(me.g2)), int(round(me.g3))],
            "name": me.name, "age": int(me.age), "type": me.type, "war": 0 if me.standin else r1(me.war), "missed": bool(me.standin),
            # age, WAR, games, WAR per full season
            "hist": [[int(h.age), r1(h.war), int(round(h.g)), r1(h.rate1)] for h in history[me.id].itertuples()],
            "deal": deals.get(me.id), "team": team.get(me.id, ""),
            "service": round(float(served.get(me.id, 0)), 1),
            "control": None if me.id in deals else control_years(
                served.get(me.id, 0), list(history[me.id].sort_values("season").war),
                [x.blend for x in p.itertuples()], me.type == "pitcher", usual[me.id]["price"],
                salary.MINIMUM[last + 1], last + 1, arb_model, arb_index) or None,
            "proj": [[r1(x.blend_10), r1(x.blend), r1(x.blend_90), r1(x.ml), r1(x.comps)]
                     for x in p.itertuples()],
            # Share of the 50 comparisons: not playing, under 1, 1 to 3, 3 or more
            "outcomes": [[round(float(np.mean(m)) * 100) for m in
                          (v == 0, (v != 0) & (v < 1), (v >= 1) & (v < 3), v >= 3)]
                         for v in y.T],
            "comps": [[c.comp, int(c.comp_season), int(c.comp_age), r1(c.comp_war),
                       [r1(c.y1), r1(c.y2), r1(c.y3), r1(c.y4), r1(c.y5)]]
                      for c in comps_by[me.id].itertuples()],
            "years": usual[me.id]["years"],
            "money": [money(by_length[n][me.id]) for n in LENGTHS],
        })
    players.sort(key=lambda p: -p["proj"][0][1])
    data = json.dumps({"season": last, "price": next(iter(usual.values()))["price"] / 1e6,
                       "minimum": salary.MINIMUM[last + 1] / 1e6, "players": players, "clubs": CLUBS,
                       "crowds": json.loads((pj.OUT / "attendance.json").read_text())}, separators=(",", ":")).replace("</", "<\\/")
    page = (pj.ROOT / "pipeline/outlook_template.html").read_text().replace("__DATA__", data)
    out = pj.ROOT / "data/outlook.html"
    out.write_text(page)
    print(f"{sum(p['deal'] is not None for p in players)} with a signed deal")
    print(f"{len(players):,} players -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
