# Gym retention dashboard

A single-file Streamlit app that reads a membership export and shows what a gym
owner needs on one screen: four headline numbers, churn by join cohort, churn by
class attendance, and a shortlist of the members most likely to leave.

Built on the Sport Services Dataset (Pinheiro and Cavique, 2020), a Lisbon
university sports facility's ERP and RFID export covering 2014 to 2019, released
under CC BY 4.0. 14,942 members, 47 columns, snapshot date 31 October 2019.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dataset ships in `data/DadosV3.csv`, so it runs with no setup. Then open the
URL Streamlit prints (usually http://localhost:8501).

## The definition of churn

A member counts as churned when their membership lasted **12 months or less**
(`EnrollmentDuration <= 12`).

They only count if they **joined at least 12 months before the snapshot date**, so
nobody is called lost before they had a fair chance to stay. That leaves 12,898
members of 14,942; the other 2,044 joined too recently to judge and are dropped
from the churn figures (not from the other panels).

Pooled 12-month churn on that basis: **59.6%** (7,683 of 12,898).

| View | 12-month churn |
| --- | --- |
| Joined 2014 | 50.1% |
| Joined 2015 | 60.6% |
| Joined 2016 | 59.4% |
| Joined 2017 | 57.1% |
| Joined 2018 | 69.5% |
| No classes attended | 67.6% |
| At least one class | 41.4% |

A date-based definition instead (membership end within 365 days of the start) gives
57.3% on the same 12,898 members, which disagrees with every cohort figure above.
The months column is the one that reproduces the numbers, so that is the one the app
uses.

Churn by recency (quartiles of `DaysWithoutFrequency`) is 39.6%, 64.2%, 73.1% and
61.5%. The fourth quartile reverses because it is dominated by long-tenure members
who visited recently and then let the membership run out. The app does not chart
those quartiles for that reason, but the figure is worth knowing before quoting one.

## The risk score is a rule, not a model

The app says this in one line above the table and it belongs here too.

Every behavioural column in this dataset (`LifetimeValue`, `NumberOfFrequencies`,
`AverageFrequency`, `AttendedClasses`, `DaysWithoutFrequency`, `NumberOfRenewals`)
is a **whole-membership total**, computed over a membership that has already ended.
A model trained on them to "predict next month" would be reading the future, and its
accuracy would be an artifact. So the app does not fake one.

Instead the score is a transparent weighted rule over things an owner can see today:

| Component | Reads | Weight | Sub-score |
| --- | --- | --- | --- |
| Days since last visit | `DaysWithoutFrequency` | 30% | 0 at 7 days or fewer, full at 90 days |
| Visits per week | `AverageFrequency` | 20% | 0 at 3 or more a week, full at none |
| Renewals so far | `NumberOfRenewals` | 20% | 0 at 3 or more, full at none |
| Classes attended | `AttendedClasses` | 15% | 0 at 8 or more, full at none |
| Tenure in months | `EnrollmentDuration` | 15% | 0 at 24 months or more, full in month one |

Each component scores 0 to 1, the risk score is 100 times the weighted sum, and
every column in the table carries its weight in a tooltip. If a swapped-in file is
missing one of those columns, that component is dropped and the rest are rescaled,
which the app states under "How the score is built".

What a gym's own export would allow: with member, door-scan, class-booking and
payment files, the same table can be built with a real forward-looking label (who
cancelled or stopped attending in the next 30 or 60 days, measured from a date before
the outcome), which is what a validated model needs. This dataset has no per-visit
timestamps, so it cannot.

The table ranks only members still active at the snapshot (3,157 of 14,942): ranking
someone whose membership has already ended is not actionable.

## Use another export

Two ways, both in the sidebar under "Data file":

- type or paste a path into the **CSV path** box, or
- set the environment variable `GYM_DATA_PATH` before starting the app.

Delimiter (`;`, `,` or tab) and column letter case are detected, so an export from
another system usually loads without edits. Required columns:

`EnrollmentStart`, `EnrollmentFinish`, `EnrollmentDuration`, `DateLastVisit`,
`LifetimeValue`

Optional, each used if present: `Id`, `DaysWithoutFrequency`, `AverageFrequency`,
`AttendedClasses`, `NumberOfRenewals`, and the ten activity flags
(`FitnessActivities`, `WaterActivities`, `CombatActivities`, `TeamActivities`,
`SpecialActivities`, `RacketActivities`, `AthleticsActivities`, `DanceActivities`,
`NatureActivities`, `OtherActivities`).

Things to change for another gym:

- The snapshot date is the latest `EnrollmentFinish` in the file. If the export has
  memberships still open with a far-future end date, set it explicitly near the top
  of `app.py`.
- `CURRENCY` at the top of `app.py` is `€`; change it if the export is in another
  currency.
- `CHURN_MONTHS` is 12. Change it if the gym thinks in quarters or years.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository (the 4.4 MB CSV is fine in a repo).
2. Go to share.streamlit.io, New app, pick the repository and branch.
3. Main file path: `app.py`. Python version: 3.12 (the pinned requirements install
   on 3.10 and up).
4. Deploy. No secrets, no API keys, no external calls at runtime.

The app is one file and one process: nothing else runs, and the CSV is read from
`data/` inside the repository.

## What this dataset cannot tell you

- No per-visit timestamps, no class timetable, no plan prices or tiers. Class
  analysis covers the 30.2% of members who attended at least one class.
- It is a university stadium sports centre, not a commercial gym: median age 23,
  2,686 members under 18, and 19 rows with age 0. Base rates will not transfer
  unchanged to a commercial club.
- Zero missing values in all 47 columns is not a virtue: the authors' ETL removed
  records with missing or inconsistent values before release, so missingness appears
  as a filtered sample instead of blanks.
- 3,157 members (21.1%) were still active at the snapshot and cannot be labelled
  either way.

## Files

```
app.py                     the whole app
requirements.txt           pinned: streamlit, pandas, plotly
README.md                  this file
.gitignore
.streamlit/config.toml     light theme, one teal accent, no default red
data/DadosV3.csv           the dataset, 4,488,165 bytes
```
