"""Game attendance: trends, what moves it, and a model that predicts it.

Run: python attendance.py   (writes data/processed/attendance.json, read by outlook.py)

Needs data/raw/gameinfo.zip from https://www.retrosheet.org/downloads/.
Attendance is the announced figure for regular-season home games. 2020 had no crowds
and 2021 had capacity limits, so neither is used to train or test.

Data: Retrosheet (www.retrosheet.org).
"""
import json
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import project as pj

FIRST = 2000          # earliest season used to train
TEST_FROM = 2012
SKIP = (2020, 2021)
MOVED = {"MON": "WAS", "FLO": "MIA", "CAL": "ANA", "OAK": "ATH"}
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTHS = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep"}
# What is known before the season starts (used for next season's estimates)
PRE = ["base", "base2", "home_w", "home_w2", "opp_draw", "opp_w", "day_of_week", "month",
       "night", "opener", "july4", "memorial", "labor", "season"]
# What is also known once the season is under way
LIVE = PRE + ["so_far", "home_form", "opp_form", "game_no"]


def games():
    with zipfile.ZipFile(pj.ROOT / "data/raw/gameinfo.zip") as z:
        d = pd.read_csv(z.open("gameinfo.csv"), low_memory=False,
                        usecols=["gid", "visteam", "hometeam", "site", "date", "number", "daynight",
                                 "attendance", "gametype", "wteam", "season"])
    d = d[(d.gametype == "regular") & (d.season >= FIRST - 3)].copy()
    for c in ("visteam", "hometeam", "wteam"):
        d[c] = d[c].replace(MOVED)
    d["att"] = pd.to_numeric(d.attendance, errors="coerce").where(lambda a: a > 0)
    d["when"] = pd.to_datetime(d.date.astype(str), format="%Y%m%d")
    return d.sort_values(["when", "number", "gid"]).reset_index(drop=True)


def team_seasons(d):
    """Win share, home crowd and how much each club draws on the road."""
    both = pd.concat([d.assign(team=d.hometeam), d.assign(team=d.visteam)])
    wins = (both.assign(w=(both.wteam == both.team).astype(float),
                        l=(both.wteam.notna() & (both.wteam != both.team)).astype(float))
            .groupby(["season", "team"])[["w", "l"]].sum())
    t = pd.DataFrame({"w": wins.w, "l": wins.l, "pct": wins.w / (wins.w + wins.l),
                      "wins162": 162 * wins.w / (wins.w + wins.l)})
    t["att"] = d.groupby(["season", "hometeam"]).att.mean().rename_axis(["season", "team"])
    # Road draw: crowd where they visit, against that park's season average
    usual = d.groupby(["season", "hometeam"]).att.transform("mean")
    t["draw"] = (d.att / usual).groupby([d.season, d.visteam]).mean().rename_axis(["season", "team"])
    return t


def features(d, t):
    d = d.copy()
    site = d.groupby(["site", "hometeam", "season"]).att.mean()
    def lag(frame, keys, k):
        # k normal seasons back: the 2020-21 crowds say nothing about demand
        season = d.season
        for _ in range(k):
            season = season - 1
            season = season.where(~season.isin(SKIP), min(SKIP) - 1)
        return frame.reindex(pd.MultiIndex.from_arrays([*keys, season])).to_numpy()
    def last(col, team, k=1):
        return t[col].reindex(pd.MultiIndex.from_arrays([d.season - k, d[team]])).to_numpy()
    # Same park a year ago; a club in a new park falls back on its old crowd
    same = lag(site, [d.site, d.hometeam], 1)
    d["base"] = np.where(np.isnan(same), lag(t.att, [d.hometeam], 1), same)
    d["base2"] = lag(t.att, [d.hometeam], 2)
    d["home_w"], d["home_w2"] = last("pct", "hometeam"), last("pct", "hometeam", 2)
    d["opp_draw"], d["opp_w"] = last("draw", "visteam"), last("pct", "visteam")
    d["day_of_week"], d["month"] = d.when.dt.dayofweek, d.when.dt.month
    d["night"] = (d.daynight == "night").astype(int)
    d["opener"] = (~d.duplicated(["season", "hometeam"])).astype(int)
    d["july4"] = ((d.month == 7) & (d.when.dt.day.between(3, 5))).astype(int)
    d["memorial"] = ((d.month == 5) & (d.when.dt.day >= 24) & d.day_of_week.isin([0, 5, 6])).astype(int)
    d["labor"] = ((d.month == 9) & (d.when.dt.day <= 7) & d.day_of_week.isin([0, 5, 6])).astype(int)
    # Season to date, counting only earlier games
    so_far = d.groupby(["season", "hometeam"]).att.transform(lambda a: a.shift().expanding().mean())
    d["so_far"] = so_far - d.base
    both = pd.concat([d[["season", "gid", "when", "number", "wteam"]].assign(team=d[c])
                      for c in ("hometeam", "visteam")]).sort_values(["when", "number", "gid"])
    both["won"] = (both.wteam == both.team).astype(float)
    g = both.groupby(["season", "team"])
    both["n"] = g.cumcount()
    both["form"] = (g.won.cumsum() - both.won + 5) / (both.n + 10)  # pulled toward .500
    form = both.set_index(["gid", "team"])[["form", "n"]]
    for side, col in (("hometeam", "home_form"), ("visteam", "opp_form")):
        key = pd.MultiIndex.from_arrays([d.gid, d[side]])
        d[col] = form.form.reindex(key).to_numpy()
        if side == "hometeam":
            d["game_no"] = form.n.reindex(key).to_numpy()
    return d


def fit(train, cols):
    m = HistGradientBoostingRegressor(learning_rate=0.04, max_iter=400, max_leaf_nodes=31,
                                      min_samples_leaf=80, random_state=0)
    return m.fit(train[cols], train.att - train.base)


def usable(d):
    return d[d.att.notna() & d.base.notna() & (d.season >= FIRST) & ~d.season.isin(SKIP)]


def backtest(d):
    """Each season predicted from earlier seasons only."""
    rows = []
    u = usable(d)
    for year in [y for y in range(TEST_FROM, int(u.season.max()) + 1) if y not in SKIP]:
        tr, te = u[u.season < year], u[u.season == year]
        out = te[["season", "att", "base"]].copy()
        out["pre"] = te.base + fit(tr, PRE).predict(te[PRE])
        out["live"] = te.base + fit(tr, LIVE).predict(te[LIVE])
        rows.append(out)
    return pd.concat(rows)


def main():
    d = games()
    t = team_seasons(d)
    d = features(d, t)
    res = backtest(d)
    score = {}
    for name, col in (("Last season's average", "base"), ("Model before the season", "pre"),
                      ("Model during the season", "live")):
        miss = (res[col] - res.att).abs()
        score[name] = {"typical": int(miss.median()), "average": int(miss.mean())}
    print(f"Test on {len(res):,} games, {TEST_FROM}-{int(res.season.max())}")
    print(pd.DataFrame(score).T.to_string())
    off = res.att - res.pre
    spread = [int(off.quantile(0.1)), int(off.quantile(0.9))]

    # ---- next season, every home club against every visitor ----
    last = int(d.season.max())
    u = usable(d)
    model = fit(u, PRE)
    teams = sorted(d[d.season == last].hometeam.unique())
    home = d[(d.season == last)].groupby("hometeam").agg(site=("site", lambda s: s.mode()[0]))
    grid = pd.MultiIndex.from_product([teams, teams, range(7), list(MONTHS), [0, 1]],
                                      names=["hometeam", "visteam", "day_of_week", "month", "night"]).to_frame(index=False)
    now = t.loc[last]
    before = t.loc[last - 1]
    base = d[d.season == last].groupby(["hometeam", "site"]).att.mean()
    grid["base"] = base.reindex(pd.MultiIndex.from_arrays([grid.hometeam, grid.hometeam.map(home.site)])).to_numpy()
    grid["base2"] = before.att.reindex(grid.hometeam).to_numpy()
    grid["home_w"] = now.pct.reindex(grid.hometeam).to_numpy()
    grid["home_w2"] = before.pct.reindex(grid.hometeam).to_numpy()
    grid["opp_draw"] = now.draw.reindex(grid.visteam).to_numpy()
    grid["opp_w"] = now.pct.reindex(grid.visteam).to_numpy()
    for c in ("opener", "july4", "memorial", "labor"):
        grid[c] = 0
    grid["season"] = last  # trees cannot extrapolate to a new year
    cap = d[d.season >= last - 3].groupby("site").att.max()
    pred = np.clip(grid.base + model.predict(grid[PRE]), 3000, cap.reindex(grid.hometeam.map(home.site)).to_numpy())
    # order: home, visitor, weekday, month, day/night
    cube = (pred / 100).round().astype(int).tolist()

    # ---- what moves a crowd, recent seasons: crowd against that park's season average ----
    r = d[d.season.between(last - 3, last) & d.att.notna()].copy()
    r["ratio"] = r.att / r.groupby(["season", "hometeam"]).att.transform("mean") - 1
    pct = lambda s: round(float(s) * 100, 1)
    effects = {
        "Day of the week": [[DAYS[k], pct(v)] for k, v in r.groupby("day_of_week").ratio.mean().items()],
        "Month": [[MONTHS[k], pct(v)] for k, v in r[r.month.isin(MONTHS)].groupby("month").ratio.mean().items()],
    }
    visitors = [[k, pct(v)] for k, v in r.groupby("visteam").ratio.mean().sort_values(ascending=False).items()]

    history = {team: [[int(s), None if s in SKIP or pd.isna(x.att) else int(x.att), round(float(x.wins162), 1)]
                      for s, x in t.xs(team, level="team").iterrows() if s >= FIRST] for team in teams}
    data = {"season": last, "teams": teams, "days": DAYS, "months": list(MONTHS.values()), "history": history,
            "effects": effects, "visitors": visitors, "cube": cube, "spread": spread, "score": score,
            "tested": [TEST_FROM, int(res.season.max()), len(res)]}
    (pj.OUT / "attendance.json").write_text(json.dumps(data, separators=(",", ":")))
    print("80% of games fell within", spread, "of the pre-season figure")
    print(effects)
    print(visitors[:5], visitors[-3:])


if __name__ == "__main__":
    main()
