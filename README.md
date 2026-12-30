# Samalytics | Contracts (portfolio demo)

Live site: https://sdisorbo.github.io/samalytics-contracts/

Public stats, a free-agent contract spreadsheet and public reports. The raw
inputs in `data/` are not in this repository. Not affiliated with MLB.

To update the site: rebuild, copy `data/outlook.html` to `docs/index.html`,
commit and push.

## Build WAR

    ../agoravenv/bin/python pipeline/build_war.py

Needs `batting.zip`, `pitching.zip`, `fielding.zip` and `allplayers.zip` from
https://www.retrosheet.org/downloads/ in `data/raw/`. Writes
`data/processed/war_by_player_team_season.csv` (1955-2026).

This is a simplified, homemade WAR. It has no fielding skill, reliever leverage
or league-strength adjustment, so it will differ from published versions.

## Projections

    ../agoravenv/bin/python pipeline/project.py            # backtest + save (about 11 min)
    ../agoravenv/bin/python pipeline/project.py "Judge"    # one player

Also needs `biodata.zip` in `data/raw/`. Backtest on 2005-2025: comps and ML beat
a 3-year weighted baseline by about 1-4% in RMSE. Their main gain is better
ranges for good players.

Both models also see regular-season games played and WAR per full season.
`pipeline/health.py` tested this: overall accuracy is unchanged, and for stars
who missed time (38 cases) it helps two seasons out but overshoots the next one
and years three to five.

The projection used is a 50/50 average of comps and ML. `pipeline/blend.py`
tests that against stacked versions.

## Player outlook page

    ../agoravenv/bin/python pipeline/outlook.py    # writes data/outlook.html

The page also shows signed free-agent deals beside our value. Extensions and
arbitration salaries are not in the spreadsheet, so some deals shown have been
replaced by an extension. The built page holds contract details from that sheet,
so keep it private too.

## Team control

`pipeline/service.py` estimates service time from game logs (run it to see the
check: 84% of free agents since 2015 come out at 5.5 years or more). Pre-arbitration
years are priced at the league minimum. Arbitration years use
`pipeline/arbitration.py`, fitted to 2006-2016 salaries from Sean Lahman's
Baseball Database (GPL, via the CRAN `Lahman` package). On 2011-2016, fitting only
on earlier seasons, its typical miss was $0.82M (28%), against $1.06M (38%) for a
fixed share of free agent value. Nothing newer than 2016 has been tested.

## Deferrals

`pipeline/deferrals.py` values deferred salary in today's money, using published
present values where found and a 4.4% discount back to the season earned
otherwise. Terms are in `data/raw/contracts/deferrals.csv`; the list is not
complete. Run the script to compare the method with the published values.

## Luxury tax

The page estimates the tax on each contract with rates set per club in
`outlook_template.html` (`TAX`), applying the expired 2026 rules to 2027. Several
clubs' rates are partly assumed. It is not a club's actual bill.

## Cash from former clubs

Trade cash is listed by hand in `data/raw/contracts/cash.csv`. No payment
schedules were found, so each amount is spread evenly over the seasons it covers.

## Photos and logos

`pipeline/photos.py` finds Wikimedia Commons photos through Wikidata's MLB player
ID (run `outlook.py`, then `photos.py`, then `outlook.py` again). Images load from
Wikimedia, with credit on each player page. Team logos load from MLB's servers and
belong to MLB; get permission before publishing.

## Salaries

    ../agoravenv/bin/python pipeline/salary.py              # match, fit, test, save
    ../agoravenv/bin/python pipeline/salary.py "Skubal" 9   # one player, 9 years

Needs the free agent spreadsheet at `data/raw/contracts/fa.xlsx`. It states no
reuse license, so keep it private (`data/` is in `.gitignore`). League minimums
in `salary.py` are approximate. Prices use our WAR, so don't compare them
directly with published $/WAR figures.

## Data credit

The information used here was obtained free of charge from and is copyrighted by
Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".

## Plan

1. WAR (done)
2. Player comparisons and career projections (done)
3. Price of a win and salary ranges (done)
4. The hub: player board, purchase requests, budget

## Crowds page

`pipeline/attendance.py` predicts home attendance from Retrosheet's `gameinfo.zip`
(put it in `data/raw/`). Run it before `outlook.py`.
