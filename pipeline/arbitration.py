"""Fit arbitration pay to real salaries (Lahman database, 1996-2016) and test it.

Run: python arbitration.py
Needs data/processed/salaries_lahman.csv, taken from the Salaries and People tables of the
Lahman R package (Sean Lahman's Baseball Database, GPL), and service_time.csv.

Pay is modelled as a share of that winter's average free agent salary, so it can be
carried forward to today. Salaries are not flagged as arbitration, so players are picked
by estimated service time.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import project as pj
import salary

FEATURES = ["arb_year", "war1", "war3", "career", "pitcher"]
SUPER_TWO = 2.13  # years of service for early arbitration (approximate)


def market_index():
    """Average yearly salary of free agent deals, by the season they start (3-year smoothed)."""
    c = salary.read_contracts()
    c = c[c.total >= salary.MINIMUM[2006]]
    index = (c.total / c.years).groupby(c.offseason).mean()
    return index.rolling(3, min_periods=1).mean()


def history():
    """One row per player and salary season, described by what he had done before it."""
    war = pj.season_table()[["id", "season", "war", "ip", "pa"]].sort_values(["id", "season"])
    war["war3"] = war.groupby("id").war.transform(lambda x: x.rolling(3, min_periods=1).sum())
    war["career"] = war.groupby("id").war.cumsum()
    war["pitcher"] = (war.ip * 4.3 > war.pa).astype(int)
    served = pd.read_csv(pj.OUT / "service_time.csv").sort_values(["id", "season"])
    served["served"] = served.groupby("id").service.cumsum()
    debut = served.groupby("id").season.min()
    served = served[served.id.map(debut) > 1990]  # earlier careers are cut off
    pay = pd.read_csv(pj.OUT / "salaries_lahman.csv").rename(columns={"retroID": "id", "yearID": "season"})
    pay = pay.groupby(["id", "season"], as_index=False).salary.sum()
    before = war.merge(served[["id", "season", "served"]], on=["id", "season"])
    before = before.assign(season=before.season + 1).rename(columns={"war": "war1"})
    return pay.merge(before, on=["id", "season"])


def arb_year(served):
    """0 for an early Super Two year, then 1, 2, 3."""
    return np.where(served < 3, 0, np.minimum(np.floor(served) - 2, 3))


def sample():
    d = history()
    d = d[(d.served >= SUPER_TWO) & (d.served < 6)].copy()
    d["minimum"] = d.season.map(salary.MINIMUM)
    d = d[d.season >= 2006]
    # Pay near the minimum means he was not yet eligible, whatever the estimate says
    d = d[d.salary > 1.3 * d.minimum]
    d["arb_year"] = arb_year(d.served)
    d["index"] = d.season.map(market_index())
    d["share"] = d.salary / d["index"]
    return d


def fit(d):
    model = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.03, max_iter=300,
                                          max_leaf_nodes=15, min_samples_leaf=60,
                                          monotonic_cst=[1, 1, 1, 1, 0])
    return model.fit(d[FEATURES], d.share)


def main():
    d = sample()
    index = market_index()
    train_end = 2010
    test = []
    for year in range(train_end + 1, 2017):  # fit only on seasons before the one tested
        t = d[d.season == year].copy()
        t["fitted"] = fit(d[d.season < year]).predict(t[FEATURES]) * index[year]
        test.append(t)
    t = pd.concat(test)

    # The old method: fixed share of minimum + price per WAR x projected WAR
    back = pd.read_csv(pj.OUT / "backtest.csv", usecols=["id", "season", "h", "blend"])
    back = back[back.h == 1].assign(season=back.season + 1)
    price = pd.read_csv(pj.OUT / "price_per_war.csv")
    price.columns = ["season"] + list(price.columns[1:])
    t = t.merge(back[["id", "season", "blend"]], on=["id", "season"]).merge(price, on="season")
    col = next(c for c in price.columns if "price" in c.lower() or "war" in c.lower())
    scale = 1e6 if t[col].max() < 1000 else 1
    share = t.arb_year.map({0: 0.23, 1: 0.29, 2: 0.41, 3: 0.59})
    t["old"] = np.maximum(t.minimum, share * (t.minimum + t[col] * scale * t.blend.clip(lower=0)))
    typical = d[d.season <= train_end].groupby("arb_year").share.median()
    t["flat"] = t.arb_year.map(typical) * t["index"]

    print(f"price column used: {col}")
    print(f"arbitration-age salaries: {len(d):,}; tested 2011-2016: {len(t):,}")
    for name in ("old", "flat", "fitted"):
        miss = (t[name] - t.salary).abs()
        print(f"  {name:6s} typical miss ${miss.median() / 1e6:.2f}M ({(miss / t.salary).median():.0%}), "
              f"average miss ${miss.mean() / 1e6:.2f}M, total predicted / total paid {t[name].sum() / t.salary.sum():.2f}")
    stars = t[t.war1 >= 4]
    print(f"stars (4+ WAR the season before), n={len(stars)}: paid ${stars.salary.mean() / 1e6:.1f}M, "
          + ", ".join(f"{n} ${stars[n].mean() / 1e6:.1f}M" for n in ("old", "flat", "fitted")))

    print("\nOne outside check, 2026 first-time salary reported at $8.5M (Gunnar Henderson):")
    war = pj.season_table()
    g = war[war.name == "Gunnar Henderson"].sort_values("season")
    g = g[g.season <= 2025]
    row = pd.DataFrame([[1, g.war.iloc[-1], g.war.tail(3).sum(), g.war.sum(), 0]], columns=FEATURES)
    print(f"  fitted ${fit(d).predict(row)[0] * index[2026] / 1e6:.1f}M")


if __name__ == "__main__":
    main()
