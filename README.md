# FIFA World Cup 2026 — Live Bracket & Prediction Solution

An end-to-end **Microsoft Fabric + Power BI** solution that captures FIFA World Cup 2026
results directly from the **official FIFA API**, builds the full knockout bracket from the
Round of 32 to the Final, fills every slot with either the **confirmed** qualified team or a
**model-predicted** team, and renders it all as a single interactive bracket visual in a
Power BI report.

![FIFA World Cup 2026 bracket visual](images/bracket.png)

> In the visual above, plain names are **confirmed** teams placed by FIFA; names prefixed with
> `~` (purple italic) are **predicted** by the regression / Monte-Carlo model. The left panel
> shows the **current group standings** that drive the Round of 32 match-ups, and each box is
> labelled with its official **Match #**.

---

## What this repo contains

| Path | Description |
|------|-------------|
| `notebooks/WC2026_Build.py` | **Main ingestion notebook.** Pulls the entire tournament from the FIFA API and builds the lakehouse model (schedule, results, group standings, knockout bracket skeleton, confirmed teams and candidate `team_list` columns). |
| `notebooks/WC2026_Regression.py` | **Prediction + bracket-visual notebook.** Runs the predictive model to fill every unconfirmed slot, enforces per-round uniqueness, and renders the bracket (plus the group-standings panel) as an inline SVG image. |
| `images/bracket.png` | Screenshot of the finished Power BI bracket visual. |

The notebooks are Fabric *native* notebooks (`notebook-content.py` format) exported as plain
Python so they are easy to read and diff. Lakehouse / workspace / model IDs are replaced with
the placeholders `{{LAKEHOUSE_ID}}`, `{{WORKSPACE_ID}}` and `{{SEMANTIC_MODEL_ID}}` — substitute
your own before importing.

---

## Single source of truth — the official FIFA API

All data is sourced from the official FIFA calendar endpoint (no scraping, no manual entry):

```
https://api.fifa.com/api/v3/calendar/matches?idCompetition=17&idSeason=285023&count=500&language=en
```

Schedules, live scores, group results and the knockout bracket placeholders (`1A`, `2B`,
`3ABCDF`, `W74`, `RU101`, ...) are all derived from this single feed, so the dashboard always
reflects the real tournament state.

---

## Architecture & data flow

```
FIFA API --> WC2026_Build (Spark) --> Lakehouse Delta tables --> WC2026_Regression (Spark)
                                                                       |
                                                                       v
                                       bracket_svg + bracket_match --> Direct Lake
                                                                       Semantic Model
                                                                       |
                                                                       v
                                                                Power BI report
```

### Lakehouse tables produced

| Table | Purpose |
|-------|---------|
| `fact_schedule` | Every match (group + knockout) with date, venue and status. |
| `fact_group_match` | Group-stage results. |
| `group_standings` | Live group tables (Played, GD, Points, rank). |
| `third_place_ranking` | Ranking of the third-placed teams that feed the Round of 32. |
| `dim_group`, `dim_team` | Group and team dimensions. |
| `bracket_match` | The knockout bracket - one row per match (73-104) with `confirmed_team1/2`, candidate `team_list1/2`, and model `potential_team1/2`. |
| `bracket_svg` | The rendered bracket as an SVG data-URI, displayed in the report. |

---

## How the bracket is filled

Each bracket slot resolves in this order:

1. **Confirmed team** - the team FIFA has actually placed in that game (once it is known).
2. **Predicted team** - produced by the model in `WC2026_Regression.py` when the slot is not
   yet confirmed (shown with a `~` prefix).

So **no slot is ever empty**: every match always shows either a confirmed or a predicted team,
all the way to the Final and the third-place play-off.

### The prediction model

`WC2026_Regression.py` builds the predictions **inside Fabric** using:

- A **logistic-regression** win-probability model trained on team strength signals - current
  form, seeding, and adaptability to host-city climate/weather conditions.
- A **Monte-Carlo simulation** that plays out the remaining group games and the entire knockout
  draw thousands of times.

Key guarantees enforced by the model:

- **`team_list` reflects the current standings.** Each Round-of-32 slot's candidate list is a
  current-position snapshot from `group_standings` and is rebuilt on every run.
- **Confirmed teams are removed** from the candidate lists so they never appear twice.
- **Per-round uniqueness** - no team appears more than once within the same round. Winners
  advance deterministically, so each subsequent round is automatically consistent.
- The **third-place play-off (Match 103)** is fed by the two semi-final losers.

---

## Power BI bracket visual

The bracket is a single SVG rendered through a column marked as an **Image URL** and shown with
a native image/`tableEx` visual. It includes:

- **Group Standings** panel on the left (top-2 green, 3rd amber, 4th grey) - the standings that
  drive the Round of 32.
- The full bracket **R32 -> R16 -> QF -> SF -> Final**, ordered so connector lines never cross.
- **Match #** label above every match-up.
- The predicted (or actual) **champion** highlighted below the Final.

> **Note:** because the image is delivered as a data-URI it must be kept under ~32,767
> characters; the SVG is intentionally compact (hex colours, minimal markup). After import you
> may need to resize the image once in the Format pane (Image height ~= 680).

---

## Deploying to Fabric

1. Create a Fabric workspace, a **Lakehouse**, a **Direct Lake semantic model** over the
   lakehouse tables, and a Power BI report.
2. Import both notebooks and replace the placeholders
   (`{{LAKEHOUSE_ID}}`, `{{WORKSPACE_ID}}`, `{{SEMANTIC_MODEL_ID}}`) with your own item IDs.
3. Run **`WC2026_Build`** first, then **`WC2026_Regression`**.
4. (Recommended) Orchestrate both with a **Data Pipeline** (`RunMain -> RunRegression`) and put
   it on a schedule so the bracket refreshes automatically as results come in. With Direct Lake
   the model reframes to the new data without an explicit refresh step.

---

## Disclaimer

Predictions are generated by a statistical model for illustration and are not affiliated with
or endorsed by FIFA. Team and competition data belong to their respective owners.
