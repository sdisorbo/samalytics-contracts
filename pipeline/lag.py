"""Does the view from 1-3 seasons ago add anything to today's projection?

Run: python lag.py   (after project.py)

For a season s+h, also use the projection made from s-1, s-2 and s-3 (with the
same blend of comps and ML, knowing only what was known then). Weights are chosen
on 2008-2016 and judged on 2017-2025.
"""
import numpy as np
import pandas as pd
from scipy.optimize import nnls

import project as pj

LAGS = (0, 1, 2, 3)
COLS = ["blend", "blend_10", "blend_50", "blend_90"]


def main():
    pj.HORIZONS = range(1, 9)  # a 3-year-old view of five years ahead is 8 years out
    s = pj.season_table()
    tables = {k: pj.features(s, k) for k in pj.FEATURES}
    last = int(s.season.max())

    base = pd.read_csv(pj.OUT / "backtest.csv")
    far = []
    for h in (6, 7, 8):
        for year in range(2004, last - h + 1):
            far += [pj.predict(d, k, year, h) for k, d in tables.items()]
        print(f"done horizon {h}", flush=True)
    # Seasons before the main backtest, needed as older views of its first years
    for year in range(2002, pj.TEST_FROM):
        far += [pj.predict(d, k, year, h) for k, d in tables.items() for h in range(1, 6)]
    every = pd.concat([base] + far, ignore_index=True)[["id", "season", "h"] + COLS]

    # Line up the views: same player, same target season, made k seasons earlier
    t = base[["id", "season", "h", "type", "actual", "base"] + COLS].copy()
    for k in LAGS[1:]:
        old = every.assign(season=every.season + k, h=every.h - k)
        old = old[old.h >= 1].rename(columns={c: f"{c}_lag{k}" for c in COLS})
        t = t.merge(old, on=["id", "season", "h"], how="left", validate="1:1")
    for c in COLS:
        t[f"{c}_lag0"] = t[c]
    t = t.merge(s[["id", "season", "war1", "war2", "war3"]],
                on=["id", "season"], how="left")
    t = t[t.season >= 2008]
    # Only players with all three earlier views, so every method sees the same rows
    full = t.dropna(subset=[f"blend_lag{k}" for k in LAGS]).copy()
    print(f"\n{len(full):,} of {len(t):,} predictions have all three earlier views")

    choose, judge = full.season <= 2016, full.season >= 2017
    weights = {"today only": {h: [1, 0, 0, 0] for h in range(1, 6)},
               "equal mix": {h: [.25] * 4 for h in range(1, 6)},
               "mostly today": {h: [.55, .25, .12, .08] for h in range(1, 6)},
               "fitted": {}}
    for h in range(1, 6):
        g = full[choose & (full.h == h)]
        w, _ = nnls(g[[f"blend_lag{k}" for k in LAGS]].to_numpy(), g.actual.to_numpy())
        weights["fitted"][h] = list(w)

    for name, w in weights.items():
        for c in COLS:
            full[f"{name}|{c}"] = sum(
                full[f"{c}_lag{k}"] * full.h.map({h: v[k] for h, v in w.items()}) for k in LAGS)

    def report(label, mask):
        g = full[mask]
        print(f"\n{label} (n={len(g):,})")
        for name in weights:
            rmse = np.sqrt(((g[f"{name}|blend"] - g.actual) ** 2).mean())
            pin = np.mean([np.maximum(q * (g.actual - g[f"{name}|blend_{int(q*100)}"]),
                                      (q - 1) * (g.actual - g[f"{name}|blend_{int(q*100)}"])).mean()
                           for q in pj.QUANTILES])
            inside = ((g.actual >= g[f"{name}|blend_10"] - .05)
                      & (g.actual <= g[f"{name}|blend_90"] + .05)).mean()
            bias = (g[f"{name}|blend"] - g.actual).mean()
            print(f"  {name:13s} rmse {rmse:.4f}  range error {pin:.4f}  inside {inside:.0%}  bias {bias:+.2f}")

    wwar_prior = (5 * full.war1 + 4 * full.war2 + 3 * full.war3) / 12
    good = full.base >= 2.5
    down = (wwar_prior >= 2) & (full.war1 < wwar_prior - 1.5)
    for period, m in (("CHOOSE 2008-2016", choose), ("JUDGE 2017-2025", judge)):
        report(f"{period}, everyone", m)
        report(f"{period}, good players", m & good)
        report(f"{period}, good player coming off a down year", m & down)
    print("\nFitted weights (today, 1, 2, 3 seasons ago):")
    for h, w in weights["fitted"].items():
        print(f"  {h} ahead: " + ", ".join(f"{v:.2f}" for v in w))

    # Earlier views of current players, for the outlook page
    now = []
    for k in LAGS[1:]:
        for h in range(1, 6):
            now += [pj.predict(d, kind, last - k, h + k).assign(lag=k)
                    for kind, d in tables.items()]
    pd.concat(now, ignore_index=True)[["id", "lag", "h"] + COLS].to_csv(
        pj.OUT / "lag_projections.csv", index=False)


if __name__ == "__main__":
    main()
