"""Price of a win from free agent contracts, and salary ranges.

Run: python salary.py             (match contracts, fit prices, test, save)
     python salary.py "Name"      (salary range for one current player)
     python salary.py "Name" 4    (same, for a 4-year deal)

Value  = league minimum x years + price of a win x projected WAR over the deal
Market = what similar free agents have actually signed for (log-linear fit)

Contracts: free agent spreadsheet, data/raw/contracts/fa.xlsx (private, no reuse
license stated). WAR is our own, so these prices are not comparable one-for-one
with published $/WAR figures.
"""
import sys
import unicodedata

import numpy as np
import openpyxl
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors

import project as pj

OUT, ROOT = pj.OUT, pj.ROOT
# Approximate league minimum by season, in dollars (check before relying on it)
MINIMUM = {2006: 327e3, 2007: 380e3, 2008: 390e3, 2009: 400e3, 2010: 400e3, 2011: 414e3,
           2012: 480e3, 2013: 490e3, 2014: 500e3, 2015: 507.5e3, 2016: 507.5e3,
           2017: 535e3, 2018: 545e3, 2019: 555e3, 2020: 563.5e3, 2021: 570.5e3,
           2022: 700e3, 2023: 720e3, 2024: 740e3, 2025: 760e3, 2026: 780e3, 2027: 780e3}


def clean(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    words = s.replace(".", "").replace("-", " ").replace("'", "").split()
    return "".join(w for w in words if w not in ("jr", "sr", "ii", "iii"))


def read_contracts():
    wb = openpyxl.load_workbook(ROOT / "data/raw/contracts/fa.xlsx", read_only=True, data_only=True)
    out = []
    for year in MINIMUM:
        header = None
        for row in wb[str(year)].iter_rows(values_only=True):
            if header is None:
                if row and row[0] == "Player":
                    header = {" ".join(str(c).split()): i for i, c in enumerate(row) if c}
                continue
            name, years, total = (row[header[k]] for k in ("Player", "Years", "Guarantee"))
            age = row[next(i for k, i in header.items() if k.startswith("Age"))]
            if (isinstance(name, str) and "," in name and isinstance(years, (int, float))
                    and isinstance(total, (int, float)) and years >= 1
                    and total >= MINIMUM[year] * 0.99):
                last, first = name.split(",", 1)
                out.append((year, f"{first.strip()} {last.strip()}", age, int(years), float(total)))
    c = pd.DataFrame(out, columns=["offseason", "player", "age", "years", "total"])
    return c.drop_duplicates(["offseason", "player", "total"])


def match(c, s):
    """Attach a Retrosheet id using name, age and recent playing time."""
    s = s.assign(key=s.name.map(clean))
    by_key = dict(tuple(s.groupby("key")))
    ids = []
    for r in c.itertuples():
        g = by_key.get(clean(r.player))
        pid = None
        if g is not None:
            g = g[g.season == r.offseason - 1]
            if isinstance(r.age, (int, float)):
                g = g[(g.age - (r.age - 1)).abs() <= 2]
            if g.id.nunique() == 1:
                pid = g.id.iloc[0]
        ids.append(pid)
    return c.assign(id=ids)


def projections(s, tables, need):
    """Blended projections for every (season, horizon) the contracts require."""
    have = pd.concat([pd.read_csv(OUT / "backtest.csv"),
                      pd.read_csv(OUT / "projections.csv")], ignore_index=True)
    done = set(zip(have.season, have.h))
    extra = [pj.predict(d, kind, year, h) for year, h in sorted(need - done)
             for kind, d in tables.items()]
    return pd.concat([have] + extra, ignore_index=True)[["id", "season", "h", "blend"]]


def stretch(path, years):
    """Projected WAR for each contract year; past year 5 decline 15% a year."""
    path = [max(v, 0) for v in path]
    while len(path) < years:
        path.append(path[-1] * 0.85)
    return path[:years]


def comp_paths(s, tables, season, ids):
    """WAR in years 1-5 for the 50 most similar earlier players."""
    out = {}
    for kind, d in tables.items():
        train = d[d.season + 5 <= season]
        test = d[(d.season == season) & d.id.isin(ids)]
        if test.empty:
            continue
        xtr, xte = pj.scaled(train, test, kind)
        idx = NearestNeighbors(n_neighbors=pj.K).fit(xtr).kneighbors(xte, return_distance=False)
        y = train[[f"y{h}" for h in pj.HORIZONS]].to_numpy()
        for pid, ix in zip(test.id, idx):
            out[pid] = y[ix]
    return out


def values(paths, years, price, minimum, centre):
    """Dollar value under each comparable's career, centred on the blended projection."""
    war = np.array([sum(stretch(p, years)) for p in paths])
    scale = sum(centre) / war.mean() if war.mean() > 0 else 0
    return minimum * years + price * war * scale


def market_features(x):
    return np.column_stack([x.war_y1, x.war_y1.clip(lower=0) ** 2, x.war_last.clip(lower=0),
                            x.age_then, (x.age_then - 30).clip(lower=0), x.pitcher,
                            x.offseason])


def main():
    s = pj.season_table()
    tables = {k: pj.features(s, k) for k in pj.FEATURES}
    raw = read_contracts()
    c = match(raw, s)
    print(f"contracts read {len(raw):,}; matched to a player with a prior season "
          f"{c.id.notna().sum():,}")
    big = c.total >= 20e6
    print(f"match rate, deals of $20M+: {c[big].id.notna().mean():.0%}")
    c = c.dropna(subset=["id"]).reset_index(drop=True)

    need = {(r.offseason - 1, h) for r in c.itertuples() for h in range(1, min(r.years, 5) + 1)}
    p = projections(s, tables, need)
    wide = p.pivot_table(index=["id", "season"], columns="h", values="blend")
    info = s.set_index(["id", "season"])
    rows = []
    for r in c.itertuples():
        key = (r.id, r.offseason - 1)
        path = wide.loc[key, list(range(1, min(r.years, 5) + 1))].tolist()
        war = stretch(path, r.years)
        me = info.loc[key]
        actual = None
        if r.offseason - 1 + r.years <= s.season.max():
            actual = sum(max(info.war.get((r.id, r.offseason + i), 0), 0) for i in range(r.years))
        rows.append((sum(war), war[0], me.war1, me.age + 1, int(me.type == "pitcher"), actual))
    c[["war_deal", "war_y1", "war_last", "age_then", "pitcher", "war_actual"]] = rows
    c["minimum"] = c.offseason.map(MINIMUM)
    c["aav"] = c.total / c.years

    # Price of a win per offseason: money above the minimum / projected WAR bought
    g = c.assign(money=c.total - c.minimum * c.years).groupby("offseason")
    price = g.money.sum() / g.war_deal.sum()
    c["tier"] = pd.cut(c.war_y1, [-9, 1, 2, 9], labels=["under 1", "1 to 2", "2+"])
    print("\nPrice of a win by offseason ($M, our WAR)")
    print(pd.DataFrame({"deals": g.size(), "price": price / 1e6}).round(2).to_string())
    recent = c[c.offseason >= 2023].assign(money=lambda x: x.total - x.minimum * x.years)
    t = recent.groupby("tier", observed=True)[["money", "war_deal"]].sum()
    print("\n2023-2027 by projected first-year WAR ($M per WAR)")
    print((t.money / t.war_deal / 1e6).round(2).to_string())

    # ---- test 1: market price, fitted only on earlier offseasons ----
    res = []
    for year in range(2011, 2028):
        tr, te = c[c.offseason.between(year - 5, year - 1)], c[c.offseason == year]
        fit = LinearRegression().fit(market_features(tr), np.log(tr.aav))
        res.append(te.assign(model=np.exp(fit.predict(market_features(te))),
                             naive=tr[tr.offseason == year - 1].aav.median()))
    res = pd.concat(res)
    print(f"\nMarket price test, 2011-2027 ({len(res):,} deals), yearly salary")
    for m in ("model", "naive"):
        off = (res[m] - res.aav).abs()
        print(f"  {m:6s} typical miss ${off.median() / 1e6:.1f}M, "
              f"{(off / res.aav).median():.0%} of the real figure")

    # ---- test 2: did the value range hold what the player went on to deliver? ----
    hits = []
    for year in range(2011, 2027):
        te = c[(c.offseason == year) & c.war_actual.notna()]
        if te.empty:
            continue
        paths = comp_paths(s, tables, year - 1, set(te.id))
        cost = price[price.index < year].tail(3).mean()  # only past prices
        for r in te.itertuples():
            centre = stretch(wide.loc[(r.id, year - 1), list(range(1, min(r.years, 5) + 1))].tolist(), r.years)
            v = values(paths[r.id], r.years, cost, r.minimum, centre)
            got = r.minimum * r.years + cost * r.war_actual
            lo, q1, q3, hi = np.quantile(v, [0.1, 0.25, 0.75, 0.9])
            hits.append((got >= lo - 1e5 and got <= hi + 1e5, got >= q1 - 1e5 and got <= q3 + 1e5,
                         got < lo - 1e5, got > hi + 1e5))
    h = np.array(hits).mean(0)
    print(f"\nValue range test, finished contracts 2011-2026 (n={len(hits):,})")
    print(f"  inside 10-90 range {h[0]:.0%} (target 80%), inside 25-75 {h[1]:.0%} (target 50%)")
    print(f"  below range {h[2]:.0%}, above range {h[3]:.0%}")

    c.drop(columns="tier").to_csv(OUT / "contracts_matched.csv", index=False)
    price.rename("price").to_csv(OUT / "price_per_war.csv")


def quotes(s, tables, ids, years=None):
    """Salary figures for current players, as one dict per player."""
    last = int(s.season.max())
    now = s[(s.season == last) & s.id.isin(ids)]
    c = pd.read_csv(OUT / "contracts_matched.csv")
    proj = pd.read_csv(OUT / "projections.csv")
    # The last three finished offseasons set the price (the current one is partial)
    price = pd.read_csv(OUT / "price_per_war.csv", index_col=0).price.loc[last - 2:last].mean()
    paths = comp_paths(s, tables, last, set(now.id))
    recent = c[c.offseason >= last - 3]
    money = LinearRegression().fit(market_features(recent), np.log(recent.aav))
    length = LinearRegression().fit(market_features(recent), recent.years)
    by_player = {pid: g.sort_values("h").blend.tolist() for pid, g in proj.groupby("id")}
    x = pd.DataFrame({"war_y1": [by_player[i][0] for i in now.id], "war_last": now.war1.to_numpy(),
                      "age_then": now.age.to_numpy() + 1,
                      "pitcher": (now.type == "pitcher").astype(int).to_numpy(),
                      "offseason": last + 1})
    market = np.exp(money.predict(market_features(x)))
    typical = np.clip(np.round(length.predict(market_features(x))), 1, 10).astype(int)
    for me, aav, usual in zip(now.itertuples(), market, typical):
        n = years or int(usual)
        war = stretch(by_player[me.id], n)
        v = values(paths[me.id], n, price, MINIMUM[last + 1], war)
        q = np.quantile(v, [0.25, 0.75, 0.1, 0.5, 0.9])
        yield {"id": me.id, "years": n, "war": war, "value": v.mean() / n,
               "low": q[0] / n, "high": q[1] / n,
               "p10": q[2] / n, "median": q[3] / n, "p90": q[4] / n, "market": float(aav), "price": price}


def show(name, years=None):
    s = pj.season_table()
    tables = {k: pj.features(s, k) for k in pj.FEATURES}
    last = int(s.season.max())
    now = s[(s.season == last) & s.name.str.contains(name, case=False, regex=False)]
    if now.empty:
        return print("No current player matches that name.")
    who = now.set_index("id")
    for r in quotes(s, tables, set(now.id), years):
        me, n = who.loc[r["id"]], r["years"]
        print(f"\n{me['name']}, age {me.age + 1:.0f} in {last + 1}: {n}-year deal")
        print(f"  projected WAR by year: {', '.join(f'{w:.1f}' for w in r['war'])}")
        print(f"  recommended  ${r['value'] / 1e6:.1f}M a year (${r['value'] * n / 1e6:.0f}M total)")
        print(f"  value range  ${r['low'] / 1e6:.1f}M to ${r['high'] / 1e6:.1f}M a year (middle half of outcomes)")
        print(f"  market guess ${r['market'] / 1e6:.1f}M a year")
    print(f"\nPrice of a win used: ${r['price'] / 1e6:.2f}M. Assumes the player is a free agent.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        show(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        main()
