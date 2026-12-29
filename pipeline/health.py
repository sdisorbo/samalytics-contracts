"""Does knowing about games missed improve the projections?

Run: python health.py   (after project.py; reruns the backtest without the games features
and compares it with backtest.csv, which has them)
"""
import numpy as np
import pandas as pd

import project as pj

EXTRA = {"g1": 1.0, "g2": 0.5, "g3": 0.5, "rate3": 2.0, "rate1": 1.0}


def main():
    new = pd.read_csv(pj.OUT / "backtest.csv")
    for kind in pj.FEATURES:
        for name in EXTRA:
            pj.FEATURES[kind].pop(name)
    s = pj.season_table()
    tables = {k: pj.features(s, k) for k in pj.FEATURES}
    last = int(s.season.max())
    res = []
    for year in range(pj.TEST_FROM, last):
        for kind, d in tables.items():
            res += [pj.predict(d, kind, year, h).assign(type=kind)
                    for h in pj.HORIZONS if year + h <= last]
        print(f"done {year}", flush=True)
    old = pd.concat(res, ignore_index=True)
    old.to_csv(pj.OUT / "health_backtest.csv", index=False)

    cols = ["blend", "blend_10", "blend_50", "blend_90"]
    t = old[["id", "season", "h", "actual", "base"] + cols].merge(
        new[["id", "season", "h"] + cols], on=["id", "season", "h"],
        suffixes=("_old", "_new"), validate="1:1")
    t = t.merge(s[["id", "season", "g1", "g2", "g3", "war2", "war3"]], on=["id", "season"])
    usual = t[["g2", "g3"]].max(axis=1)
    hurt = ((5 * t.war2 + 3 * t.war3) / 8 >= 2) & (t.g1 < 0.7 * usual)

    def report(label, m):
        g = t[m]
        print(f"\n{label} (n={len(g):,}), actual average {g.actual.mean():.2f}")
        for v in ("old", "new"):
            rmse = np.sqrt(((g[f"blend_{v}"] - g.actual) ** 2).mean())
            pin = np.mean([np.maximum(q * (g.actual - g[f"blend_{int(q * 100)}_{v}"]),
                                      (q - 1) * (g.actual - g[f"blend_{int(q * 100)}_{v}"])).mean()
                           for q in pj.QUANTILES])
            print(f"  {v}: rmse {rmse:.4f}  range error {pin:.4f}  average projection {g[f'blend_{v}'].mean():.2f}")

    for period, m in (("2005-2014", t.season <= 2014), ("2015-2025", t.season >= 2015)):
        report(f"{period}, everyone", m)
        report(f"{period}, good players", m & (t.base >= 2.5))
        report(f"{period}, good player who missed time", m & hurt)
        report(f"{period}, good player who missed time, next season only", m & hurt & (t.h == 1))


    # Stars (5+ WAR in earlier seasons) who then played under 60% of their usual games
    stars = ((5 * t.war2 + 3 * t.war3) / 8 >= 5) & (t.g1 < 0.6 * usual)
    print(f"\nStars who missed time: {len(t[stars][['id', 'season']].drop_duplicates())} cases")
    print(t[stars].groupby("h")[["actual", "blend_old", "blend_new"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
