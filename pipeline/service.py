"""Estimate each player's major league service time from Retrosheet game logs.

Run: python service.py   (writes data/processed/service_time.csv and prints a check)

Retrosheet has no roster days, so this is an estimate: each season counts the days from
first to last game played (172 days = one year), limited for players who appeared only
now and then. It misses injured-list time before a first or after a last game.
"""
import pandas as pd

import project as pj

YEAR = 172
# Calendar days one appearance can stand for
GAP = {"hitter": 2.0, "reliever": 3.5, "starter": 6.5}


def appearances():
    """One row per player and regular-season game."""
    keep = []
    for name, extra in (("batting", []), ("pitching", ["p_gs"])):
        use = ["gid", "id", "date", "stattype", "gametype"] + extra
        for c in pd.read_csv(pj.ROOT / f"data/raw/{name}.zip", usecols=use,
                             chunksize=500_000, low_memory=False):
            c = c[(c.stattype == "value") & (c.gametype == "regular") & (c.date // 10000 >= 1990)]
            keep.append(c.assign(pitched=name == "pitching", start=c.get("p_gs", 0)))
    a = pd.concat(keep)[["gid", "id", "date", "pitched", "start"]]
    a["start"] = pd.to_numeric(a.start, errors="coerce").fillna(0)
    return a.groupby(["id", "gid", "date"], as_index=False)[["pitched", "start"]].max()


def season_service():
    a = appearances()
    a["day"] = pd.to_datetime(a.date.astype(str), format="%Y%m%d")
    a["season"] = a.day.dt.year
    s = a.groupby(["id", "season"]).agg(first=("day", "min"), last=("day", "max"), g=("gid", "size"),
                                         pitched=("pitched", "sum"), starts=("start", "sum"))
    role = pd.Series("hitter", index=s.index)
    role[s.pitched > s.g / 2] = "reliever"
    role[s.starts > s.g / 2] = "starter"
    span = (s["last"] - s["first"]).dt.days + 1
    days = pd.concat([span, s.g * role.map(GAP)], axis=1).min(axis=1)
    # 2020 was 67 days long and counted as a full year
    days = days.where(days.index.get_level_values("season") != 2020, days * YEAR / 67)
    return (days.clip(upper=YEAR) / YEAR).rename("service").reset_index()


def main():
    s = season_service()
    s.to_csv(pj.OUT / "service_time.csv", index=False)
    total = s.groupby(["id", "season"]).service.sum().groupby("id").cumsum()

    # Check: players signing major league free agent deals should have about 6 or more years
    import salary
    c = salary.match(salary.read_contracts(), pj.season_table()).dropna(subset=["id"])
    c = c[(c.offseason >= 2015) & (c.total >= 3e6)]
    at = c.apply(lambda r: total.loc[r.id].loc[:r.offseason - 1].max(), axis=1)
    print(f"free agents checked: {len(at)}; estimate >= 5.5 years: {(at >= 5.5).mean():.0%}, "
          f">= 5: {(at >= 5).mean():.0%}, median {at.median():.1f}")


if __name__ == "__main__":
    main()
