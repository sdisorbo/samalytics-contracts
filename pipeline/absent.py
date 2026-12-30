"""Add players who missed the whole latest season in the majors.

Their last season stands in for it, one year older (see project.season_table).
Run after listing a name in data/raw/contracts/absent.csv: python absent.py
It adds only their rows to the saved projections, without rerunning the backtest.
"""
import pandas as pd

import project as pj


def main():
    s = pj.season_table()
    last = int(s.season.max())
    ids = set(s[s.standin].id)
    proj, comps = [], []
    for kind in pj.FEATURES:
        d = pj.features(s, kind)
        if not d.standin.any():
            continue
        for h in pj.HORIZONS:
            p = pj.predict(d, kind, last, h)
            proj.append(p[p.id.isin(ids)].drop(columns="actual"))
        c = pj.comps_list(d, kind, last)
        comps.append(c[c.id.isin(ids)])
    for name, new in (("projections.csv", proj), ("comps.csv", comps)):
        old = pd.read_csv(pj.OUT / name)
        pd.concat([old[~old.id.isin(ids)], *new]).to_csv(pj.OUT / name, index=False)
    print(pd.concat(proj)[["name", "h", "blend"]].to_string(index=False))


if __name__ == "__main__":
    main()
