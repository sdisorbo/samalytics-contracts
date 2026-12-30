"""Player comparisons and 5-season WAR projections, with a walk-forward backtest.

Run: python project.py            (backtest + projections for the latest season)
     python project.py "Judge"    (show one player from the saved results)

Three methods, all predicting WAR 1-5 seasons ahead:
  baseline  3-year weighted WAR and age, linear fit
  comps     the 50 most similar player seasons of the past (KNN)
  ml        gradient boosted trees
  blend     average of comps and ml (the one used)
A player who is out of the majors in a future season counts as 0 WAR.

Data: Retrosheet (www.retrosheet.org).
"""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/processed"
HORIZONS = range(1, 6)
QUANTILES = (0.1, 0.5, 0.9)
K = 50
TEST_FROM = 2005

# Comparison features and how much each one counts when finding similar players
# g = games played; rate = WAR per full season, so an injury is not read as decline
COMMON = {"age": 3.0, "war1": 2.0, "war2": 1.5, "war3": 1.0,
          "g1": 1.0, "g2": 0.5, "g3": 0.5, "rate3": 2.0, "rate1": 1.0}
FEATURES = {
    "hitter": {**COMMON, "pa1": 1.0, "pa2": 0.5, "bb_rate": 1.0, "k_rate": 1.0,
               "iso": 1.0, "obp": 1.0, "sb_rate": 0.5},
    "pitcher": {**COMMON, "ip1": 1.0, "ip2": 0.5, "k_rate": 1.5, "bb_rate": 1.0,
                "hr_rate": 0.75, "ra9": 1.0, "start_share": 2.0},
}


def season_table():
    """One row per player-season with rates, history, age and future WAR."""
    raw = pd.read_csv(OUT / "war_by_player_team_season.csv")
    s = raw.drop(columns=["team", "name"]).groupby(["id", "season"], as_index=False).sum()
    names = raw.drop_duplicates("id").set_index("id")["name"]

    # Stretch shortened seasons (1981, 1994, 1995, 2020) to a full schedule
    teams = raw.groupby("season").team.nunique()
    total = raw.groupby("season").war.sum()
    scale = ((1000 * teams / 30) / total).where(lambda x: x > 1.05, 1.0)
    counts = [c for c in s.columns if c not in ("id", "season")]
    s[counts] = s[counts].mul(s.season.map(scale), axis=0)

    with zipfile.ZipFile(ROOT / "data/raw/biodata.zip") as z:
        bio = pd.read_csv(z.open("biofile0.csv"), usecols=["id", "birthdate"])
    born = pd.to_datetime(bio.set_index("id").birthdate.astype("Int64").astype(str),
                          format="%Y%m%d", errors="coerce")
    b = s.id.map(born)
    s["age"] = s.season - b.dt.year - (b.dt.month > 6)  # age on June 30

    by_id = s.set_index(["id", "season"])
    def shifted(col, lag):
        idx = pd.MultiIndex.from_arrays([s.id, s.season + lag])
        return by_id[col].reindex(idx).to_numpy()

    for col in ("war", "pa", "ip", "g"):
        for i in (1, 2, 3):
            s[f"{col}{i}"] = np.nan_to_num(shifted(col, 1 - i))
    # WAR per full season of playing time, so missing games is not read as playing badly.
    # Small samples are pulled toward an ordinary 1 WAR.
    hitter = s.ip * 4.3 <= s.pa
    for name, weights, ballast in (("rate3", (5, 4, 3), 5.0), ("rate1", (1, 0, 0), 0.4)):
        war = sum(w * s[f"war{i}"] for i, w in enumerate(weights, 1))
        full = sum(w * np.where(hitter, s[f"pa{i}"] / 600, s[f"ip{i}"] / 150)
                   for i, w in enumerate(weights, 1))
        s[name] = (war + ballast) / (full + ballast)

    last = s.season.max()
    for h in HORIZONS:
        # 0 if the player did not appear; unknown if the season has not happened
        s[f"y{h}"] = np.where(s.season + h <= last, np.nan_to_num(shifted("war", h)), np.nan)

    s["type"] = np.where(s.ip * 4.3 > s.pa, "pitcher", "hitter")
    s["name"] = s.id.map(names)
    s = s[((s.pa >= 50) | (s.ip >= 20)) & s.age.between(18, 46)].reset_index(drop=True)
    return add_absent(s, last)


def add_absent(s, last):
    """Listed players who did not appear last season: repeat their latest one, a year older."""
    s["standin"] = False
    path = ROOT / "data/raw/contracts/absent.csv"
    if not path.exists():
        return s
    listed = s[s.name.isin(pd.read_csv(path).player)].sort_values("season").drop_duplicates("id", keep="last")
    gone = listed[listed.season == last - 1]
    return pd.concat([s, gone.assign(season=last, age=gone.age + 1, standin=True,
                                     **{f"y{h}": np.nan for h in HORIZONS})], ignore_index=True)


def features(s, kind):
    """Rate stats for one player type, compared with the same season's average."""
    d = s[s.type == kind].copy()
    if kind == "hitter":
        ab = (d.pa - d.b_w - d.b_hbp).clip(lower=1)  # close enough to at-bats
        d["bb_rate"] = d.b_w / d.pa
        d["k_rate"] = d.b_k / d.pa
        d["iso"] = (d.b_d + 2 * d.b_t + 3 * d.b_hr) / ab
        d["obp"] = (d.b_h + d.b_w + d.b_hbp) / d.pa
        d["sb_rate"] = d.b_sb / d.pa
        rates = ["bb_rate", "k_rate", "iso", "obp", "sb_rate"]
    else:
        bf = d.ip.clip(lower=1) * 4.3
        d["k_rate"] = d.p_k / bf
        d["bb_rate"] = d.p_w / bf
        d["hr_rate"] = d.p_hr / bf
        d["ra9"] = d.p_r / d.ip.clip(lower=1) * 9
        d["start_share"] = (d.p_gs * 5.5 / d.ip.clip(lower=1)).clip(0, 1)
        rates = ["k_rate", "bb_rate", "hr_rate", "ra9"]
    # Era adjustment uses only players from the same season
    g = d.groupby("season")[rates]
    d[rates] = (d[rates] - g.transform("mean")) / g.transform("std")
    d[rates] = d[rates].clip(-4, 4).fillna(0)
    return d


def matrix(d, kind):
    cols = list(FEATURES[kind])
    return d[cols].to_numpy(float), cols


def scaled(train, test, kind):
    xtr, cols = matrix(train, kind)
    xte, _ = matrix(test, kind)
    mean, std = xtr.mean(0), xtr.std(0) + 1e-9
    w = np.array([FEATURES[kind][c] for c in cols])
    return (xtr - mean) / std * w, (xte - mean) / std * w


def predict(d, kind, year, h):
    """Predict season year+h for players in `year`, using only what was known then."""
    train = d[d.season + h <= year]
    test = d[d.season == year]
    y = train[f"y{h}"].to_numpy()
    out = test[["id", "name", "season", "age"]].assign(h=h, actual=test[f"y{h}"])

    def simple(x):
        wwar = (5 * x.war1 + 4 * x.war2 + 3 * x.war3) / 12
        return np.column_stack([wwar, x.age - 29, (x.age - 29) ** 2])

    base = LinearRegression().fit(simple(train), y)
    out["base"] = base.predict(simple(test))
    resid = np.quantile(y - base.predict(simple(train)), QUANTILES)
    for q, r in zip(QUANTILES, resid):
        out[f"base_{int(q * 100)}"] = out.base + r

    xtr, xte = scaled(train, test, kind)
    nn = NearestNeighbors(n_neighbors=K).fit(xtr)
    idx = nn.kneighbors(xte, return_distance=False)
    out["comps"] = y[idx].mean(1)
    for q in QUANTILES:
        out[f"comps_{int(q * 100)}"] = np.quantile(y[idx], q, axis=1)

    xtr, cols = matrix(train, kind)
    xte, _ = matrix(test, kind)
    args = dict(learning_rate=0.04, max_iter=150, max_leaf_nodes=15,
                min_samples_leaf=60, random_state=0)
    out["ml"] = HistGradientBoostingRegressor(**args).fit(xtr, y).predict(xte)
    preds = [HistGradientBoostingRegressor(loss="quantile", quantile=q, **args)
             .fit(xtr, y).predict(xte) for q in QUANTILES]
    for q, p in zip(QUANTILES, np.sort(np.array(preds), axis=0)):
        out[f"ml_{int(q * 100)}"] = p
    # Best of the combinations tried in blend.py: a plain 50/50 average
    for c in ("", "_10", "_50", "_90"):
        out["blend" + c] = (out["ml" + c] + out["comps" + c]) / 2
    return out


def score(r):
    rows = []
    for m in ("base", "comps", "ml", "blend"):
        err = r[m] - r.actual
        rows.append({
            "method": m,
            "rmse": np.sqrt((err ** 2).mean()),
            "mae_median": (r[f"{m}_50"] - r.actual).abs().mean(),
            "r": r[m].corr(r.actual),
            "bias": err.mean(),
            "in_range": ((r.actual >= r[f"{m}_10"] - 0.05) & (r.actual <= r[f"{m}_90"] + 0.05)).mean(),
            "below": (r.actual < r[f"{m}_10"] - 0.05).mean(),
            "above": (r.actual > r[f"{m}_90"] + 0.05).mean(),
        })
    return pd.DataFrame(rows).set_index("method")


def comps_list(d, kind, year, n=10):
    """The closest earlier player seasons for each current player, with what came next."""
    train = d[d.season + 5 <= year]
    test = d[d.season == year]
    xtr, xte = scaled(train, test, kind)
    dist, idx = NearestNeighbors(n_neighbors=n * 4).fit(xtr).kneighbors(xte)
    rows = []
    for pid, ds, ix in zip(test.id, dist, idx):
        seen = set()
        for dd, i in zip(ds, ix):
            c = train.iloc[i]
            if c.id in seen or c.id == pid:
                continue
            seen.add(c.id)
            rows.append((pid, c["name"], c.season, c.age, dd, c.war1,
                         *[c[f"y{h}"] for h in HORIZONS]))
            if len(seen) == n:
                break
    return pd.DataFrame(rows, columns=["id", "comp", "comp_season", "comp_age", "distance",
                                       "comp_war", "y1", "y2", "y3", "y4", "y5"])


def show(name):
    proj = pd.read_csv(OUT / "projections.csv")
    comps = pd.read_csv(OUT / "comps.csv")
    hits = proj[proj.name.str.contains(name, case=False, regex=False)]
    for pid, p in hits.groupby("id"):
        print(f"\n{p.name.iloc[0]}, age {p.age.iloc[0]:.0f} in {p.season.iloc[0]}")
        t = p.assign(season=p.season + p.h)
        print(t[["season", "blend_10", "blend_50", "blend_90", "blend", "comps", "ml"]]
              .round(1).to_string(index=False))
        print("Closest comparisons:")
        print(comps[comps.id == pid].drop(columns=["id", "distance"]).round(1).to_string(index=False))
    if hits.empty:
        print("No current player matches that name.")


def main():
    s = season_table()
    last = int(s.season.max())
    tables = {k: features(s, k) for k in FEATURES}

    results = []
    for year in range(TEST_FROM, last):
        for kind, d in tables.items():
            for h in HORIZONS:
                if year + h <= last:
                    results.append(predict(d, kind, year, h).assign(type=kind))
    res = pd.concat(results, ignore_index=True)
    res.to_csv(OUT / "backtest.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"Backtest: players in {TEST_FROM}-{last - 1}, {len(res):,} predictions")
    for kind, g in res.groupby("type"):
        for h, gh in g.groupby("h"):
            print(f"\n{kind}s, {h} season(s) ahead (n={len(gh):,})")
            print(score(gh).round(3).to_string())
    stars = res[(res.h == 1) & (res.base >= 2.5)]
    print(f"\nPlayers the baseline rates 2.5+ WAR, next season (n={len(stars):,})")
    print(score(stars).round(3).to_string())

    now = pd.concat([predict(d, k, last, h) for k, d in tables.items() for h in HORIZONS])
    now.drop(columns="actual").to_csv(OUT / "projections.csv", index=False)
    pd.concat([comps_list(d, k, last) for k, d in tables.items()]).to_csv(OUT / "comps.csv", index=False)
    print(f"\nSaved projections for {now.id.nunique():,} players from {last}")


if __name__ == "__main__":
    show(sys.argv[1]) if len(sys.argv) > 1 else main()
