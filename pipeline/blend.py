"""Ways of combining the comparison (KNN) and ML models.

Run: python blend.py   (needs backtest.csv from project.py)

average  mean of the two
stacked  ML that also sees what the comparisons went on to do
history  stacked, plus longer career history
The winner is picked on 2005-2014 and judged on 2015-2025.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors

import project as pj

FIRST_ROW = 1965  # needs ten earlier seasons to draw comparisons from
NEAR = ["near_mean", "near_10", "near_50", "near_90", "near_out"]
HISTORY = ["wwar", "war4", "war5", "career", "years"]
ARGS = dict(learning_rate=0.04, max_iter=150, max_leaf_nodes=15,
            min_samples_leaf=60, random_state=0)


def add_history(s):
    s = s.sort_values(["id", "season"]).copy()
    war = s.set_index(["id", "season"]).war
    for i in (4, 5):
        idx = pd.MultiIndex.from_arrays([s.id, s.season - i + 1])
        s[f"war{i}"] = np.nan_to_num(war.reindex(idx).to_numpy())
    s["wwar"] = (5 * s.war1 + 4 * s.war2 + 3 * s.war3) / 12
    s["career"] = s.groupby("id").war.cumsum()
    s["years"] = s.groupby("id").cumcount() + 1
    return s


def near_features(d, kind, h):
    """What the 50 closest players did h seasons later, using only earlier outcomes."""
    out = pd.DataFrame(np.nan, index=d.index, columns=NEAR)
    for year in range(FIRST_ROW, int(d.season.max()) + 1):
        train, test = d[d.season + h <= year], d[d.season == year]
        xtr, xte = pj.scaled(train, test, kind)
        idx = NearestNeighbors(n_neighbors=pj.K).fit(xtr).kneighbors(xte, return_distance=False)
        y = train[f"y{h}"].to_numpy()[idx]
        out.loc[test.index] = np.column_stack(
            [y.mean(1), *np.quantile(y, pj.QUANTILES, axis=1), (y == 0).mean(1)])
    return out


def fit(d, kind, year, h, extra):
    train = d[(d.season + h <= year) & (d.season >= FIRST_ROW)]
    test = d[d.season == year]
    cols = list(pj.FEATURES[kind]) + NEAR + extra
    y = train[f"y{h}"]
    out = test[["id", "season"]].assign(h=h)
    out["mean"] = HistGradientBoostingRegressor(**ARGS).fit(train[cols], y).predict(test[cols])
    q = [HistGradientBoostingRegressor(loss="quantile", quantile=a, **ARGS)
         .fit(train[cols], y).predict(test[cols]) for a in pj.QUANTILES]
    for a, p in zip(pj.QUANTILES, np.sort(np.array(q), axis=0)):
        out[f"q{int(a * 100)}"] = p
    return out


def pinball(actual, pred, a):
    gap = actual - pred
    return np.maximum(a * gap, (a - 1) * gap).mean()


def main():
    base = pd.read_csv(pj.OUT / "backtest.csv")
    s = add_history(pj.season_table())
    last = int(s.season.max())
    parts = {"stacked": [], "history": []}
    for kind in pj.FEATURES:
        d = pj.features(s, kind)
        for h in pj.HORIZONS:
            dh = d.join(near_features(d, kind, h))
            for year in range(pj.TEST_FROM, last - h + 1):
                parts["stacked"].append(fit(dh, kind, year, h, []))
                parts["history"].append(fit(dh, kind, year, h, HISTORY))
            print(f"done {kind} {h}", flush=True)

    for c in ["", "_10", "_50", "_90"]:
        base["average" + c] = (base["ml" + c] + base["comps" + c]) / 2
    for name, frames in parts.items():
        got = pd.concat(frames).rename(columns={"mean": name, "q10": f"{name}_10",
                                               "q50": f"{name}_50", "q90": f"{name}_90"})
        base = base.merge(got, on=["id", "season", "h"], how="left", validate="1:1")
    base.to_csv(pj.OUT / "blend_backtest.csv", index=False)

    good = base.base >= 2.5
    for label, m in (("CHOOSE 2005-2014", base.season <= 2014), ("JUDGE 2015-2025", base.season >= 2015)):
        for who, mask in (("all players", m), ("good players", m & good)):
            g = base[mask]
            print(f"\n{label}, {who} (n={len(g):,})")
            for name in ("base", "comps", "ml", "average", "stacked", "history"):
                rmse = np.sqrt(((g[name] - g.actual) ** 2).mean())
                pin = np.mean([pinball(g.actual, g[f"{name}_{int(a * 100)}"], a) for a in pj.QUANTILES])
                inside = ((g.actual >= g[f"{name}_10"] - .05) & (g.actual <= g[f"{name}_90"] + .05)).mean()
                print(f"  {name:8s} rmse {rmse:.4f}  range error {pin:.4f}  inside {inside:.0%}")


if __name__ == "__main__":
    main()
