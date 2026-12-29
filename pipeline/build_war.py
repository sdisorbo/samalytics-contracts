"""Simplified, homemade WAR from Retrosheet daily logs (1955-2025).

Run: python build_war.py
Reads the zips in ../data/raw without unpacking them; writes ../data/processed/.

Included: batting (wOBA), steals, position adjustment, park factor,
pitching (half runs allowed, half FIP). Not included: fielding skill,
reliever leverage, league-strength difference.

The information used here was obtained free of charge from and is copyrighted by
Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, OUT = ROOT / "data/raw", ROOT / "data/processed"
FIRST = 1955

# Standard positional adjustments, runs per full season (Retrosheet d_pos codes)
POS_ADJ = {2: 12.5, 3: -12.5, 4: 2.5, 5: 2.5, 6: 7.5, 7: -7.5, 8: 2.5, 9: -7.5}
DH_ADJ = -17.5
# Raw counts carried into the output for player comparisons
STATS_BAT = ["b_h", "b_d", "b_t", "b_hr", "b_w", "b_hbp", "b_k", "b_sb"]
STATS_PIT = ["p_hr", "p_w", "p_k", "p_r", "p_gs"]


def load(name, cols):
    """Regular-season rows from FIRST onward, read in chunks to save memory."""
    keep = []
    use = ["gid", "id", "team", "stattype", "gametype", "date", "site", "vishome"] + cols
    for c in pd.read_csv(RAW / f"{name}.zip", usecols=use, chunksize=500_000, low_memory=False):
        c = c[(c.stattype == "value") & (c.gametype == "regular") & (c.date // 10000 >= FIRST)]
        keep.append(c.assign(season=c.date // 10000))
    df = pd.concat(keep, ignore_index=True)
    df[cols] = df[cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    return df


def park_factors(bat):
    """Team-season park factor: runs per game at home vs away, 3 years, half regressed."""
    game = bat.groupby(["season", "gid", "team", "vishome"], as_index=False).b_r.sum()
    game["total"] = game.groupby("gid").b_r.transform("sum")
    rpg = game.groupby(["season", "team", "vishome"]).total.agg(["sum", "count"])
    rows = []
    for (season, team), _ in rpg.groupby(level=[0, 1]):
        window = rpg[(rpg.index.get_level_values(1) == team)
                     & (rpg.index.get_level_values(0).isin(range(season - 2, season + 1)))]
        t = window.groupby(level=2).sum()
        if not {"h", "v"} <= set(t.index):
            rows.append((season, team, 1.0))
            continue
        raw = (t.loc["h", "sum"] / t.loc["h", "count"]) / (t.loc["v", "sum"] / t.loc["v", "count"])
        rows.append((season, team, 1 + (raw - 1) * 0.5))
    return pd.DataFrame(rows, columns=["season", "team", "pf"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bcols = ["b_pa", "b_ab", "b_r", "b_h", "b_d", "b_t", "b_hr", "b_sf", "b_hbp", "b_w",
             "b_iw", "b_k", "b_sb", "b_cs"]
    pcols = ["p_ipouts", "p_hr", "p_r", "p_w", "p_hbp", "p_k", "p_gs"]
    bat = load("batting", bcols)
    pit = load("pitching", pcols)
    fld = load("fielding", ["d_pos", "d_ifouts"])
    pf = park_factors(bat)

    people = pd.read_csv(RAW / "allplayers.zip", low_memory=False)
    people = people[people.season >= FIRST]
    names = people.drop_duplicates("id").set_index("id")
    names = names["first"].fillna("") + " " + names["last"].fillna("")
    use = people.groupby(["season", "id"])[["g", "g_p", "g_dh"]].sum()
    # Skip pitchers' own hitting, but keep two-way players who also DH
    hitters = use[(use.g_p < 0.5 * use.g) | (use.g_dh >= 20)].index

    # League environment per season
    games = bat.groupby("season").gid.nunique()
    team_games = games * 2
    lg_p = pit.groupby("season")[pcols].sum()
    lg_ra9 = lg_p.p_r / lg_p.p_ipouts * 27
    rpw = 1.5 * lg_ra9 + 3  # runs per win

    # ---- position players ----
    key = ["season", "team", "id"]
    b = bat.groupby(key, as_index=False)[bcols].sum()
    b = b[pd.MultiIndex.from_frame(b[["season", "id"]]).isin(hitters)].merge(pf, on=["season", "team"])
    singles = b.b_h - b.b_d - b.b_t - b.b_hr
    b["num"] = (0.69 * (b.b_w - b.b_iw) + 0.72 * b.b_hbp + 0.89 * singles
                + 1.27 * b.b_d + 1.62 * b.b_t + 2.10 * b.b_hr)
    b["den"] = b.b_ab + b.b_w - b.b_iw + b.b_sf + b.b_hbp
    lg = b.groupby("season")[["num", "den", "b_pa", "b_r", "b_sb", "b_cs"]].sum()
    woba = b.season.map(lg.num / lg.den)
    bat_runs = ((b.num - woba * b.den) / 1.2
                - (b.pf - 1) / 2 * b.season.map(lg.b_r / lg.b_pa) * b.b_pa)
    run_sb = 0.2 * b.b_sb - 0.41 * b.b_cs
    lg_run = (0.2 * lg.b_sb - 0.41 * lg.b_cs) / lg.b_pa
    base_runs = run_sb - b.season.map(lg_run) * b.b_pa

    f = fld[fld.d_pos.isin(POS_ADJ)].copy()
    f["adj"] = f.d_pos.map(POS_ADJ) * f.d_ifouts / (162 * 27)
    pos = f.groupby(key, as_index=False).adj.sum()
    dh = people.groupby(key, as_index=False).g_dh.sum()
    b = b.assign(runs=bat_runs + base_runs).merge(pos, on=key, how="left").merge(dh, on=key, how="left")
    b["runs"] += b.adj.fillna(0) + DH_ADJ * b.g_dh.fillna(0) / 162

    # Replacement level: position players share 570 WAR per 2430 games
    waa = b.runs / b.season.map(rpw)
    per_pa = (570 * games / 2430 - waa.groupby(b.season).sum()) / b.groupby("season").b_pa.sum()
    b["war"] = waa + b.season.map(per_pa) * b.b_pa

    # ---- pitchers ----
    pit["sp_outs"] = pit.p_ipouts * pit.p_gs
    p = pit.groupby(key, as_index=False)[pcols + ["sp_outs"]].sum()
    p = p[p.p_ipouts > 0].merge(pf, on=["season", "team"])
    ip = p.p_ipouts / 3
    fip_raw = (13 * p.p_hr + 3 * (p.p_w + p.p_hbp) - 2 * p.p_k) / ip
    lg_fip_raw = (13 * lg_p.p_hr + 3 * (lg_p.p_w + lg_p.p_hbp) - 2 * lg_p.p_k) / (lg_p.p_ipouts / 3)
    fip = fip_raw + p.season.map(lg_ra9 - lg_fip_raw)
    ra = (0.5 * p.p_r / ip * 9 + 0.5 * fip) / (1 + (p.pf - 1) / 2)
    waa = (p.season.map(lg_ra9) - ra) / 9 * ip / p.season.map(rpw)
    # Starters get more replacement credit per inning than relievers
    weight = (p.sp_outs + 0.65 * (p.p_ipouts - p.sp_outs)) / 3
    per_ip = (430 * games / 2430 - waa.groupby(p.season).sum()) / weight.groupby(p.season).sum()
    p["war"] = waa + p.season.map(per_ip) * weight

    # ---- combine ----
    out = pd.concat([
        b[key + STATS_BAT + ["b_pa", "war"]].rename(columns={"war": "bat_war", "b_pa": "pa"}),
        p[key + STATS_PIT + ["p_ipouts", "war"]].rename(columns={"war": "pit_war"}),
    ]).groupby(key, as_index=False).sum()
    out["war"] = out.bat_war + out.pit_war
    out["ip"] = out.p_ipouts / 3
    out["name"] = out.id.map(names)
    out = out[key + ["name", "pa", "ip", "bat_war", "pit_war", "war"] + STATS_BAT + STATS_PIT]
    # Regular-season games appeared in (allplayers.zip also counts playoffs and All-Star games)
    played = pd.concat([bat[key + ["gid"]], pit[key + ["gid"]]]).drop_duplicates()
    out = out.merge(played.groupby(key).size().rename("g").reset_index(), on=key, how="left")
    out.to_csv(OUT / "war_by_player_team_season.csv", index=False)

    # ---- check against team records ----
    res = bat.drop_duplicates(["gid", "team"])[["season", "gid", "team"]]
    runs = bat.groupby(["gid", "team"]).b_r.sum().rename("rs").reset_index()
    runs["ra"] = runs.groupby("gid").rs.transform("sum") - runs.rs
    res = res.merge(runs, on=["gid", "team"])
    res["win"] = np.select([res.rs > res.ra, res.rs < res.ra], [1.0, 0.0], 0.5)
    rec = res.groupby(["season", "team"]).win.agg(["mean", "count"])
    rec = rec.join(out.groupby(["season", "team"]).war.sum()).dropna()
    rec["wins162"] = rec["mean"] * 162
    rec["war162"] = rec.war * 162 / rec["count"]
    slope, icept = np.polyfit(rec.war162, rec.wins162, 1)
    err = (rec.wins162 - (icept + slope * rec.war162)).abs()
    print(f"team-seasons {len(rec)}  r={rec.war162.corr(rec.wins162):.3f}  "
          f"slope={slope:.2f}  zero-WAR team={icept:.1f} wins  mean miss={err.mean():.1f} wins")
    recent = rec[rec.index.get_level_values(0) >= 2015]
    print(f"2015+: r={recent.war162.corr(recent.wins162):.3f}")

    season = out.groupby(["season", "id", "name"], as_index=False)[["pa", "ip", "war"]].sum()
    print(f"player-seasons {len(season)}, seasons {season.season.min()}-{season.season.max()}")
    for yr in (2025, 2001):
        print(f"\nTop 10, {yr}")
        print(season[season.season == yr].nlargest(10, "war")[["name", "pa", "ip", "war"]]
              .round(1).to_string(index=False))


if __name__ == "__main__":
    main()
