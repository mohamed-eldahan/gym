"""Gym retention dashboard.

Reads a membership export (default: data/DadosV3.csv, the Sport Services Dataset,
a Lisbon university sports facility's ERP and RFID export, 2014-2019, CC BY 4.0)
and shows four headline numbers, churn by join cohort, churn by class attendance,
and a rule-based risk ranking.

Churn here means a membership that lasted 12 months or less, counted only for
members who joined at least 12 months before the snapshot date, so nobody is
counted as churned before they had a fair chance to stay.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = APP_DIR / "data" / "DadosV3.csv"

CHURN_MONTHS = 12
CURRENCY = "\u20ac"

ACCENT = "#2F6F64"
INK = "#1F2937"
MUTED = "#6B7280"
GRID = "#E9EDEB"

REQUIRED_COLUMNS = [
    "EnrollmentStart",
    "EnrollmentFinish",
    "EnrollmentDuration",
    "DateLastVisit",
    "LifetimeValue",
]

ACTIVITY_FLAGS = {
    "Fitness": "FitnessActivities",
    "Water": "WaterActivities",
    "Combat": "CombatActivities",
    "Team": "TeamActivities",
    "Special": "SpecialActivities",
    "Racket": "RacketActivities",
    "Athletics": "AthleticsActivities",
    "Dance": "DanceActivities",
    "Nature": "NatureActivities",
    "Other": "OtherActivities",
}

# (key, label, source column, weight, how the sub-score works)
COMPONENTS = [
    (
        "recency",
        "Days since last visit",
        "DaysWithoutFrequency",
        0.30,
        "Zero points at 7 days or fewer without a visit, rising to full points at 90 days.",
    ),
    (
        "frequency",
        "Visits per week",
        "AverageFrequency",
        0.20,
        "Zero points at 3 or more visits a week, full points at none.",
    ),
    (
        "renewals",
        "Renewals so far",
        "NumberOfRenewals",
        0.20,
        "Zero points at 3 or more renewals, full points at none.",
    ),
    (
        "classes",
        "Classes attended",
        "AttendedClasses",
        0.15,
        "Zero points at 8 or more classes, full points at none.",
    ),
    (
        "tenure",
        "Tenure in months",
        "EnrollmentDuration",
        0.15,
        "Zero points at 24 months or more, full points in the first month.",
    ),
]

CSS = """
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 2rem; max-width: 980px;}
  h1 {font-size: 1.65rem; letter-spacing: -0.01em; margin-bottom: .1rem;}
  [data-testid="stMetricValue"] {font-size: 1.7rem;}
  [data-testid="stMetricLabel"] {color: #6B7280;}
  @media (max-width: 720px) {
    [data-testid="stHorizontalBlock"] {flex-wrap: wrap; gap: .4rem;}
    [data-testid="stColumn"], [data-testid="column"] {
      min-width: 100% !important; flex: 1 1 100% !important; width: 100% !important;
    }
    .st-key-kpis [data-testid="stColumn"], .st-key-kpis [data-testid="column"] {
      min-width: calc(50% - .4rem) !important; flex: 1 1 calc(50% - .4rem) !important;
    }
    .block-container {padding-left: .9rem; padding-right: .9rem;}
    h1 {font-size: 1.5rem;}
  }
</style>
"""


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def read_table(path: Path) -> pd.DataFrame:
    """Read a membership export, detecting the delimiter."""
    with open(path, "r", encoding="utf-8-sig", errors="replace") as handle:
        first_line = handle.readline()
    separator = max([";", ",", "\t"], key=first_line.count)
    if first_line.count(separator) == 0:
        separator = ","
    frame = pd.read_csv(path, sep=separator, low_memory=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def match_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Allow the expected column names in any letter case."""
    wanted = (
        REQUIRED_COLUMNS
        + [component[2] for component in COMPONENTS]
        + list(ACTIVITY_FLAGS.values())
        + ["Id", "LastPeriodStart", "LastPeriodFinish", "NumberOfActivities"]
    )
    lower = {str(column).lower(): column for column in frame.columns}
    rename = {}
    for name in wanted:
        if name in frame.columns:
            continue
        hit = lower.get(name.lower())
        if hit is not None:
            rename[hit] = name
    return frame.rename(columns=rename)


@st.cache_data(show_spinner=False)
def load_frame(path_str: str, modified: float) -> pd.DataFrame:
    return read_table(Path(path_str))


def sub_score(key: str, values: pd.Series) -> pd.Series:
    numbers = pd.to_numeric(values, errors="coerce").fillna(0.0)
    if key == "recency":
        return np.clip((numbers - 7.0) / 83.0, 0.0, 1.0)
    if key == "frequency":
        return np.clip(1.0 - numbers / 3.0, 0.0, 1.0)
    if key == "renewals":
        return np.clip(1.0 - numbers / 3.0, 0.0, 1.0)
    if key == "classes":
        return np.clip(1.0 - numbers / 8.0, 0.0, 1.0)
    return np.clip((24.0 - numbers) / 24.0, 0.0, 1.0)


def prepare(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    data = frame.copy()

    for column in ("EnrollmentStart", "EnrollmentFinish", "DateLastVisit"):
        data[column] = pd.to_datetime(data[column], errors="coerce")
    for column in (
        "EnrollmentDuration",
        "LifetimeValue",
        "DaysWithoutFrequency",
        "AverageFrequency",
        "AttendedClasses",
        "NumberOfRenewals",
    ):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=["EnrollmentStart", "EnrollmentDuration"]).reset_index(drop=True)

    snapshot = data["EnrollmentFinish"].max()
    if pd.isna(snapshot):
        snapshot = data["EnrollmentStart"].max()

    data["join_year"] = data["EnrollmentStart"].dt.year
    data["eligible"] = data["EnrollmentStart"] <= snapshot - pd.DateOffset(months=CHURN_MONTHS)
    data["churned"] = data["EnrollmentDuration"] <= CHURN_MONTHS
    data["active"] = data["EnrollmentFinish"] >= snapshot

    flags = {
        name: (pd.to_numeric(data[column], errors="coerce").fillna(0) > 0)
        for name, column in ACTIVITY_FLAGS.items()
        if column in data.columns
    }
    if flags:
        held = pd.DataFrame(flags)
        data["activity"] = held.apply(
            lambda row: " + ".join(row.index[row.values].tolist()) or "None", axis=1
        )
        data["activities"] = held.apply(lambda row: set(row.index[row.values]), axis=1)
    else:
        data["activity"] = "Unknown"
        data["activities"] = [set() for _ in range(len(data))]

    available = [item for item in COMPONENTS if item[2] in data.columns]
    total_weight = sum(item[3] for item in available) or 1.0
    score = pd.Series(0.0, index=data.index)
    for key, _label, column, weight, _note in available:
        points = (weight / total_weight) * sub_score(key, data[column])
        data[f"points_{key}"] = (100 * points).round(0)
        score = score + points
    data["risk"] = (100 * score).round(0).astype(int)

    return data, pd.Timestamp(snapshot)


# --------------------------------------------------------------------------
# charts
# --------------------------------------------------------------------------
def bar_chart(labels: list[str], values: list[float], counts: list[int], pooled: float) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            width=0.55 if len(labels) <= 3 else 0.62,
            marker_color=ACCENT,
            marker_line_width=0,
            text=[f"{value:.1f}%" for value in values],
            textposition="outside",
            textfont=dict(size=12, color=INK),
            cliponaxis=False,
            customdata=counts,
            hovertemplate="%{x}<br>12-month churn %{y:.1f}%<br>members %{customdata:,}<extra></extra>",
        )
    )
    figure.add_hline(y=pooled, line=dict(color=MUTED, width=1, dash="dot"))
    figure.update_layout(
        height=300,
        margin=dict(l=6, r=6, t=26, b=6),
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
        font=dict(family='-apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif', size=12, color=INK),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=INK, size=12)),
        yaxis=dict(
            range=[0, 100],
            ticksuffix="%",
            showgrid=True,
            gridcolor=GRID,
            griddash="dot",
            zeroline=False,
            tickfont=dict(size=11, color=MUTED),
            title=None,
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickmode="array",
            tickvals=labels,
            ticktext=labels,
            automargin=True,
            tickfont=dict(size=11, color=INK),
            title=None,
        ),
    )
    return figure


def cohort_frame(eligible: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        eligible.groupby("join_year")
        .agg(members=("churned", "size"), churn=("churned", "mean"))
        .reset_index()
        .sort_values("join_year")
    )
    grouped["churn"] = grouped["churn"] * 100
    return grouped


def attendance_frame(eligible: pd.DataFrame) -> pd.DataFrame:
    labels = ["No classes", "At least one class"]
    masks = [eligible["AttendedClasses"] == 0, eligible["AttendedClasses"] >= 1]
    rows = []
    for label, mask in zip(labels, masks):
        subset = eligible[mask]
        rows.append(
            {
                "label": label,
                "members": len(subset),
                "churn": float(subset["churned"].mean() * 100) if len(subset) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# page
# --------------------------------------------------------------------------
st.set_page_config(page_title="Gym retention dashboard", page_icon=None, layout="centered")
st.markdown(CSS, unsafe_allow_html=True)

env_path = os.environ.get("GYM_DATA_PATH", "").strip()
default_path = env_path or str(DEFAULT_DATA)

with st.sidebar:
    st.markdown("### Filters")
    with st.expander("Data file", expanded=False):
        path_text = st.text_input(
            "CSV path",
            value=default_path,
            help=(
                "Point this at another export to reuse the dashboard. "
                "You can also set the GYM_DATA_PATH environment variable."
            ),
        )
    st.caption(
        "Filters apply to every panel below. Charts use members who joined at least "
        f"{CHURN_MONTHS} months before the snapshot, the only ones whose 12-month churn is known."
    )

data_path = Path(path_text.strip()).expanduser()
if not data_path.is_file():
    st.error(
        f"No CSV at {data_path}. Put the export in data/ next to app.py, or give another path "
        "in the sidebar."
    )
    st.stop()

raw = load_frame(str(data_path), data_path.stat().st_mtime)
raw = match_columns(raw)
missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
if missing:
    st.error(
        "This CSV is missing required columns: "
        + ", ".join(missing)
        + ". Expected at least: "
        + ", ".join(REQUIRED_COLUMNS)
        + "."
    )
    st.stop()

data, snapshot = prepare(raw)
snapshot_text = snapshot.strftime("%d %b %Y")

with st.sidebar:
    years = sorted(int(year) for year in data["join_year"].dropna().unique())
    picked_years = st.multiselect("Join year", years, default=years, format_func=lambda y: str(y))

    activity_options = [
        name for name in ACTIVITY_FLAGS if data["activities"].apply(lambda s: name in s).any()
    ]
    picked_activities = st.multiselect(
        "Activity",
        activity_options,
        default=activity_options,
        help="Members holding any of the selected activity flags. A member can hold more than one.",
    )

    max_tenure = int(np.nanmax(data["EnrollmentDuration"])) if len(data) else 0
    min_tenure = st.slider(
        "Minimum tenure (months)",
        min_value=0,
        max_value=max(0, max_tenure),
        value=0,
        step=1,
        help="Keep only members whose membership has lasted at least this many months.",
    )

view = data[data["join_year"].isin(picked_years)]
if activity_options:
    if picked_activities:
        view = view[view["activities"].apply(lambda held: bool(held & set(picked_activities)))]
    else:
        view = view.iloc[0:0]
if min_tenure > 0:
    view = view[view["EnrollmentDuration"] >= min_tenure]

st.title("Gym retention")
st.caption(
    f"{len(data):,} members, joined {int(data['join_year'].min())} to "
    f"{int(data['join_year'].max())}, snapshot {snapshot_text}. "
    "Sport Services Dataset, a Lisbon university sports facility, CC BY 4.0."
)

if view.empty:
    st.warning("No members match these filters. Widen the join year, activity or minimum tenure.")
    st.stop()

eligible = view[view["eligible"]]
churn_rate = float(eligible["churned"].mean() * 100) if len(eligible) else float("nan")
pooled_all = float(data.loc[data["eligible"], "churned"].mean() * 100)
median_tenure = float(view["EnrollmentDuration"].median())
median_paid = float(pd.to_numeric(view["LifetimeValue"], errors="coerce").median())

kpis = st.container(key="kpis")
with kpis:
    first, second = st.columns(2)
    with first:
        st.metric("Members in view", f"{len(view):,}", help="Members left after the sidebar filters.")
        st.caption(f"of {len(data):,} in the file")
    with second:
        st.metric(
            "12-month churn",
            "\u2014" if np.isnan(churn_rate) else f"{churn_rate:.1f}%",
            help=(
                f"Share of members whose membership lasted {CHURN_MONTHS} months or less, among those "
                f"who joined at least {CHURN_MONTHS} months before the snapshot."
            ),
        )
        st.caption(f"n = {len(eligible):,} eligible" if len(eligible) else "no eligible members")

    third, fourth = st.columns(2)
    with third:
        st.metric(
            "Median tenure",
            f"{median_tenure:.0f} mo",
            help="Median membership length in months, of the members in view.",
        )
        st.caption(f"n = {len(view):,}")
    with fourth:
        st.metric(
            "Median total paid",
            f"{CURRENCY}{median_paid:,.0f}",
            help="Median LifetimeValue: everything the member has paid so far.",
        )
        st.caption(f"n = {len(view):,}")

st.write("")

left, right = st.columns(2)

with left:
    st.markdown("**Churn by join cohort**")
    cohorts = cohort_frame(eligible)
    if cohorts.empty:
        st.info("No eligible members in view.")
    else:
        st.plotly_chart(
            bar_chart(
                [str(int(year)) for year in cohorts["join_year"]],
                [float(value) for value in cohorts["churn"]],
                [int(value) for value in cohorts["members"]],
                pooled_all,
            ),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption(
            " \u00b7 ".join(
                f"{int(year)}: {members:,}"
                for year, members in zip(cohorts["join_year"], cohorts["members"])
            )
            + f". Dotted: all {pooled_all:.1f}%."
        )

with right:
    st.markdown("**Churn by class attendance**")
    if "AttendedClasses" not in data.columns:
        st.info("This file has no AttendedClasses column, so there is no class view.")
    else:
        attendance = attendance_frame(eligible)
        if attendance["members"].sum() == 0:
            st.info("No eligible members in view.")
        else:
            st.plotly_chart(
                bar_chart(
                    list(attendance["label"]),
                    [float(value) for value in attendance["churn"]],
                    [int(value) for value in attendance["members"]],
                    pooled_all,
                ),
                width="stretch",
                config={"displayModeBar": False},
            )
            st.caption(
                " \u00b7 ".join(
                    f"{label}: {members:,}"
                    for label, members in zip(attendance["label"], attendance["members"])
                )
                + f". Dotted: all {pooled_all:.1f}%."
            )

if min_tenure > CHURN_MONTHS:
    st.info(
        f"A minimum tenure above {CHURN_MONTHS} months removes every churned member by "
        "definition, so both churn panels read 0%. Lower the filter to see the churn picture."
    )

st.write("")
st.markdown("**Members at highest risk**")
st.caption(
    "A rule, not a validated model: every behaviour column in this file is a whole-membership "
    "total, so a real next-month model needs visit-level history, which a gym's own export "
    "(members, door scans, class bookings, payments) would allow."
)

pool = view[view["active"]].sort_values("risk", ascending=False)
if pool.empty:
    st.info(
        "No member in view is still active at the snapshot, so there is nothing left to rank. "
        "Loosen the filters."
    )
else:
    table = pool.head(20).copy()
    table["Total paid"] = pd.to_numeric(table["LifetimeValue"], errors="coerce")
    identifiers = (
        table["Id"].astype(str).str.slice(0, 8) if "Id" in table.columns else table.index.astype(str)
    )
    columns = {"Member": identifiers, "Risk": table["risk"]}
    columns.update(
        {
            "Tenure (mo)": table["EnrollmentDuration"],
            "Days since visit": table.get("DaysWithoutFrequency"),
            "Visits/week": table.get("AverageFrequency"),
            "Classes": table.get("AttendedClasses"),
            "Renewals": table.get("NumberOfRenewals"),
        }
    )
    if "activities" in table.columns and table["activities"].apply(bool).any():
        columns["Activity"] = table["activity"]
    columns["Total paid"] = table["Total paid"]
    display = pd.DataFrame(columns)
    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config={
            "Member": st.column_config.TextColumn(
                "Member",
                width="small",
                help="First 8 characters of the membership Id. The CSV download carries the full Id.",
            ),
            "Activity": st.column_config.TextColumn(
                "Activity", width="small", help="Activity flags the member holds."
            ),
            "Tenure (mo)": st.column_config.NumberColumn(
                "Tenure (mo)",
                format="%d",
                help="Membership length in months so far. Weight in the score: 15%.",
            ),
            "Days since visit": st.column_config.NumberColumn(
                "Days since visit",
                format="%d",
                help="Days without a visit at the snapshot. Weight in the score: 30%.",
            ),
            "Visits/week": st.column_config.NumberColumn(
                "Visits/week",
                format="%.2f",
                help="Average visits per week over the membership. Weight: 20%.",
            ),
            "Classes": st.column_config.NumberColumn(
                "Classes", format="%d", help="Classes attended in total. Weight: 15%."
            ),
            "Renewals": st.column_config.NumberColumn(
                "Renewals", format="%d", help="Renewals so far. Weight: 20%."
            ),
            "Total paid": st.column_config.NumberColumn(
                f"Total paid ({CURRENCY})",
                format=f"{CURRENCY}%.0f",
                help="Everything this member has paid so far.",
            ),
            "Risk": st.column_config.ProgressColumn(
                "Risk",
                min_value=0,
                max_value=100,
                format="%d",
                help="Sum of the weighted components, 0 to 100.",
            ),
        },
    )
    st.caption(
        f"Ranked among the {len(pool):,} members in view still active at the snapshot. "
        "Member shows the first 8 characters of the Id; the download carries the full Id."
    )

    with st.expander("How the score is built"):
        available = [item for item in COMPONENTS if item[2] in data.columns]
        total_weight = sum(item[3] for item in available)
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Component": label,
                        "Reads": column,
                        "Weight": f"{weight / total_weight * 100:.0f}%",
                        "Sub-score": note,
                    }
                    for _key, label, column, weight, note in available
                ]
            ),
            hide_index=True,
            width="stretch",
        )
        missing = [item[1] for item in COMPONENTS if item[2] not in data.columns]
        if missing:
            st.caption(
                "Not in this file, so left out and the remaining weights rescaled: "
                + ", ".join(missing)
                + "."
            )
        st.caption(
            "Each component scores 0 (no risk) to 1 (full risk) on the rule above; the risk score "
            "is 100 times the weighted sum. Nothing here is fitted to the data, so read it as a "
            "shortlist for a phone call, not a probability."
        )

    export_columns = [
        column
        for column in [
            "Id",
            "activity",
            "EnrollmentDuration",
            "DaysWithoutFrequency",
            "AverageFrequency",
            "AttendedClasses",
            "NumberOfRenewals",
            "LifetimeValue",
            "risk",
        ]
        + [f"points_{item[0]}" for item in COMPONENTS if f"points_{item[0]}" in pool.columns]
        if column in pool.columns
    ]
    st.download_button(
        "Download the full ranking (CSV)",
        data=pool[export_columns].to_csv(index=False).encode("utf-8"),
        file_name="member_risk_scores.csv",
        mime="text/csv",
    )

st.write("")
st.caption(
    f"Churn = membership of {CHURN_MONTHS} months or less, among members who joined at least "
    f"{CHURN_MONTHS} months before the snapshot, so recent joiners are not counted as lost. "
    "Source: Sport Services Dataset (Pinheiro and Cavique, 2020), CC BY 4.0."
)
