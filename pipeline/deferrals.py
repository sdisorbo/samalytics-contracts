"""Value deferred salary in today's money.

Run: python deferrals.py   (compares the estimate with published present values)

Terms are collected by hand in data/raw/contracts/deferrals.csv. Like the luxury tax
calculation, a deferred dollar is discounted back to the season it was earned, not to
the signing date.
"""
import pandas as pd

import project as pj

RATE = 0.044  # assumed yearly discount rate, close to the federal mid-term rate


def terms():
    return pd.read_csv(pj.ROOT / "data/raw/contracts/deferrals.csv")


def estimate(total, deferred, pay_first, pay_last, first, years):
    """Present value of a deal, treating salary and deferrals as evenly spread."""
    lag = (pay_first + pay_last) / 2 - (first + (years - 1) / 2)
    return total - deferred + deferred * (1 + RATE) ** -lag


def apply(deals, names):
    """Add the adjusted yearly value to each deal that has deferral terms."""
    ids = {name: pid for pid, name in names.items()}
    used, skipped = 0, []
    for r in terms().itertuples():
        d = deals.get(ids.get(r.player))
        if d is None or abs(d["total"] - r.total_m) > 0.05 * r.total_m:
            skipped.append(r.player)
            continue
        if pd.notna(r.published_pv_m):
            value, how = r.published_pv_m, "published"
        else:
            value = estimate(r.total_m, r.deferred_m, r.pay_first, r.pay_last,
                             d["end"] - d["years"] + 1, d["years"])
            how = "estimated"
        d.update(aav_now=round(d["total"] / d["years"] * value / r.total_m, 1), how=how,
                 deferred=None if pd.isna(r.deferred_m) else float(r.deferred_m),
                 defer_source=r.source,
                 pay_later=None if pd.isna(r.pay_first) else [int(r.pay_first), int(r.pay_last)])
        used += 1
    print(f"{used} deals adjusted for deferrals; not matched: {', '.join(skipped) or 'none'}")


def main():
    # Contract seasons for the deals that have a published value to compare with
    seasons = {"Shohei Ohtani": (2024, 10), "Mookie Betts": (2021, 12), "Rafael Devers": (2024, 10),
               "Kyle Tucker": (2026, 4), "Tarik Skubal": (2027, 9)}
    for r in terms().itertuples():
        if r.player in seasons:
            mine = estimate(r.total_m, r.deferred_m, r.pay_first, r.pay_last, *seasons[r.player])
            print(f"{r.player:15s} stated ${r.total_m:.0f}M  published ${r.published_pv_m:.1f}M  "
                  f"estimate ${mine:.1f}M  off by {mine / r.published_pv_m - 1:+.1%}")


if __name__ == "__main__":
    main()
