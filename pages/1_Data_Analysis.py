from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy as np
import pandas as pd
import streamlit as st

# Path to data/H2.csv, built from this file's location
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "H2.csv"

# Numeric-looking columns that are really IDs (not quantities)
ID_COLUMNS = ["Agent", "Company"]

# Numeric-looking columns that are really IDs (not quantities)
ID_COLUMNS = ["Agent", "Company"]

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


# @st.cache_data is a Streamlit decorator
# A decorator modifies how a function behaves
# Here, Streamlit caches the result of load_data()
@st.cache_data
def load_data_app():
    return pd.read_csv(DATA_PATH)


def show_fig(fig):
    """Show a matplotlib figure in Streamlit, then free its memory."""
    st.pyplot(fig)
    plt.close(fig)



def rate_bar(column, title, order=None, figsize=(6, 3)):
    """Bar chart of the cancellation rate for each value of a column."""
    rate = df.groupby(column)["IsCanceled"].mean()
    if order is not None:
        rate = rate.reindex(order)
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(rate.index.astype(str), rate.values, color="#55A868")
    ax.set_ylabel("Cancellation rate")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)
    st.subheader(title)
    show_fig(fig)
    st.caption(
        f"Highest cancellation rate: {rate.idxmax()} ({rate.max():.1%}). "
        f"Lowest: {rate.idxmin()} ({rate.min():.1%})."
    )



def show_fig(fig):
    """Show a matplotlib figure in Streamlit, then free its memory."""
    st.pyplot(fig)
    plt.close(fig)



def rate_bar(column, title, order=None, figsize=(6, 3)):
    """Bar chart of the cancellation rate for each value of a column."""
    rate = df.groupby(column)["IsCanceled"].mean()
    if order is not None:
        rate = rate.reindex(order)
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(rate.index.astype(str), rate.values, color="#55A868")
    ax.set_ylabel("Cancellation rate")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)
    st.subheader(title)
    show_fig(fig)
    st.caption(
        f"Highest cancellation rate: {rate.idxmax()} ({rate.max():.1%}). "
        f"Lowest: {rate.idxmin()} ({rate.min():.1%})."
    )



st.title("Data Analysis")
st.write("A first look at the City Hotel dataset.")

df = load_data_app()

st.header("**1. Basic information**")

c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{df.shape[0]:,}")
c2.metric("Columns", df.shape[1])
c3.metric("Cancellation rate", f"{df['IsCanceled'].mean():.1%}")

st.subheader("First 10 rows")
st.dataframe(df.head(10), use_container_width=True)
st.caption("df.head(10)")

st.header("**2. Column types**")
types_df = pd.DataFrame(
    {"column": df.columns, "type": df.dtypes.astype(str).values}
)
st.dataframe(types_df, use_container_width=True, hide_index=True)
st.caption("df.dtypes.astype(str).values")

st.header("**3. Missing values**")
missing = df.isna().sum()
# missing > 0: keeps only columns that contain missing values.
# .sort_values(ascending=False): sorts them from the highest number of missing values to the lowest.
missing = missing[missing > 0].sort_values(ascending=False)

if missing.empty:
    st.success("No missing values.")
else:
    missing_df = pd.DataFrame(
        {
            "column": missing.index,
            "missing": missing.values,
            "percent": (missing.values / len(df) * 100).round(2),
        }
    )
    st.dataframe(missing_df, use_container_width=True, hide_index=True)
    st.caption(
        "The text NULL in the file is read as missing. For Agent and Company "
        "it means 'no agent' or 'no company'."
    )
    st.caption("df.isna().sum()")


st.header("4. Summary statistics")
st.dataframe(df.describe().T, use_container_width=True)
st.caption("df.describe()")


# ---------- 5. Duplicates ----------
st.header("5. Duplicate rows")
n_dup = int(df.duplicated().sum())
d1, d2 = st.columns(2)
d1.metric("Exact duplicate rows", f"{n_dup:,}")
d2.metric("Share of all rows", f"{n_dup / len(df):.1%}")
st.caption(
    "A duplicate means every one of the 31 columns is identical. Some may be "
    "genuine separate bookings, but they are removed before modeling so the "
    "same record cannot appear in both train and test."
)

# ---------- 6. Unusual values ----------
st.header("6. Invalid or unusual values")
guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]
nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
checks = {
    "Adults = 0": df["Adults"] == 0,
    "No guests at all (adults + children + babies = 0)": guests == 0,
    "Zero nights booked": nights == 0,
    "ADR = 0": df["ADR"] == 0,
    "ADR < 0": df["ADR"] < 0,
    "ADR > 500": df["ADR"] > 500,
    "Lead time > 365 days": df["LeadTime"] > 365,
    "Country missing": df["Country"].isna(),
    "MarketSegment = Undefined": df["MarketSegment"].astype(str).str.strip() == "Undefined",
    "Meal = Undefined": df["Meal"].astype(str).str.strip() == "Undefined",
}
unusual_df = pd.DataFrame(
    {
        "check": list(checks.keys()),
        "rows": [int(m.sum()) for m in checks.values()],
        "percent": [round(m.mean() * 100, 2) for m in checks.values()],
    }
)
st.dataframe(unusual_df, use_container_width=True, hide_index=True)

# ---------- 7. Category cardinality ----------
st.header("7. Categorical columns")
cat_cols = list(df.select_dtypes(include=["object", "string"]).columns) + [
    c for c in ID_COLUMNS if c in df.columns
]
card_df = pd.DataFrame(
    {
        "column": cat_cols,
        "unique values": [df[c].nunique() for c in cat_cols],
        "most common": [str(df[c].mode().iloc[0]) for c in cat_cols],
        "share of most common": [
            f"{df[c].value_counts(normalize=True).iloc[0]:.1%}" for c in cat_cols
        ],
    }
)
st.dataframe(card_df, use_container_width=True, hide_index=True)
st.caption(
    "Agent and Company are ID numbers, so they are listed here and left out of "
    "the numeric statistics below. High-cardinality columns such as Country, "
    "Agent and Company cannot be one-hot encoded naively."
)

# ---------- 8. Skewness and outliers ----------
st.header("8. Skewness and outliers")
num = df.select_dtypes("number").drop(
    columns=["IsCanceled", "IsRepeatedGuest"] + ID_COLUMNS, errors="ignore"
)
q1, q3 = num.quantile(0.25), num.quantile(0.75)
iqr = q3 - q1
is_outlier = (num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)
skew_df = pd.DataFrame(
    {
        "column": num.columns,
        "skewness": num.skew().round(2).values,
        "outliers (IQR rule)": is_outlier.sum().values,
        "percent": (is_outlier.mean() * 100).round(2).values,
    }
).sort_values("skewness", key=abs, ascending=False)
st.dataframe(skew_df, use_container_width=True, hide_index=True)
st.caption(
    "Outliers use the 1.5 x IQR rule. For columns that are mostly 0 (such as "
    "Babies), every non-zero value is flagged, so read those rows with care."
)

col_choice = st.selectbox(
    "Look at one numeric column", num.columns,
    index=list(num.columns).index("LeadTime"),
)
fig_s, (ax_h, ax_b) = plt.subplots(1, 2, figsize=(9, 3))
ax_h.hist(num[col_choice].dropna(), bins=40, color="#4C72B0")
ax_h.set_xlabel(col_choice)
ax_h.set_ylabel("Number of bookings")
ax_b.boxplot(num[col_choice].dropna(), vert=False)
ax_b.set_xlabel(col_choice)
show_fig(fig_s)



# ---------- 9. Guests and length of stay ----------
st.header("9. Guests and length of stay")

nights = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
guests = df["Adults"] + df["Children"].fillna(0) + df["Babies"]

g1, g2, g3, g4 = st.columns(4)
g1.metric("Average nights", f"{nights.mean():.1f}")
g2.metric("Average guests", f"{guests.mean():.1f}")
g3.metric("With children or babies", f"{((df['Children'].fillna(0) + df['Babies']) > 0).mean():.1%}")
g4.metric("Repeated guests", f"{df['IsRepeatedGuest'].mean():.1%}")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Length of stay")
    stay = nights.clip(upper=14).value_counts().sort_index()
    fig_n, ax_n = plt.subplots(figsize=(5, 3))
    ax_n.bar(stay.index.astype(int).astype(str), stay.values, color="#DD8452")
    ax_n.set_xlabel("Nights (14 = 14 or more)")
    ax_n.set_ylabel("Number of bookings")
    show_fig(fig_n)
    st.caption(f"The most common stay is {int(stay.idxmax())} night(s).")
with c2:
    st.subheader("Number of adults")
    adults = df["Adults"].clip(upper=4).value_counts().sort_index()
    fig_a, ax_a = plt.subplots(figsize=(5, 3))
    ax_a.bar(adults.index.astype(int).astype(str), adults.values, color="#DD8452")
    ax_a.set_xlabel("Adults (4 = 4 or more)")
    ax_a.set_ylabel("Number of bookings")
    show_fig(fig_a)
    st.caption(f"Most bookings are for {int(adults.idxmax())} adult(s).")

# ---------- 10. Category breakdowns ----------
st.header("10. Category breakdowns")
st.write("Share of bookings in each category (top 8 shown).")


def share_bar(column, title):
    """Horizontal bar chart of how many bookings fall in each category."""
    values = df[column].astype(str).str.strip().value_counts(normalize=True).head(8)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.barh(values.index[::-1], values.values[::-1] * 100, color="#64B5CD")
    ax.set_xlabel("% of bookings")
    st.subheader(title)
    show_fig(fig)


share_columns = [
    ("Country", "Country"),
    ("MarketSegment", "Market segment"),
    ("DistributionChannel", "Distribution channel"),
    ("CustomerType", "Customer type"),
    ("Meal", "Meal package"),
    ("DepositType", "Deposit type"),
    ("ReservedRoomType", "Reserved room type"),
    ("AssignedRoomType", "Assigned room type"),
]
for i in range(0, len(share_columns), 2):
    left, right = st.columns(2)
    with left:
        share_bar(*share_columns[i])
    with right:
        share_bar(*share_columns[i + 1])



# ---------- 11. Plots ----------
st.header("11. Cancellation plots")

#Plot 1: how many bookings were canceled
st.subheader("Canceled vs not canceled")
counts = df["IsCanceled"].value_counts().sort_index()
fig1, ax1 = plt.subplots(figsize=(4, 3))
ax1.bar(["Not canceled (0)", "Canceled (1)"], 
        counts.values,
        color=["#4C72B0", "#C44E52"])
ax1.set_ylabel("Number of bookings")
for i, v in enumerate(counts.values):
    ax1.text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom")
ax1.set_ylim(0, counts.max() * 1.2)
show_fig(fig1)

# Plot 2: lead time for canceled vs not canceled
st.subheader("Lead time and cancellation")
fig2, ax2 = plt.subplots(figsize=(7, 3.5))
ax2.hist(df.loc[df["IsCanceled"] == 0, "LeadTime"], bins=40,
         alpha=0.6, label="Not canceled", color="#4C72B0")
ax2.hist(df.loc[df["IsCanceled"] == 1, "LeadTime"], bins=40,
         alpha=0.6, label="Canceled", color="#C44E52")
ax2.set_xlabel("Lead time (days)")
ax2.set_ylabel("Number of bookings")
ax2.legend()
show_fig(fig2)
st.caption("Bookings made far in advance are canceled more often.")

# Plot 3: cancellation rate by arrival month
st.subheader("Cancellation rate by arrival month")
month_rate = (
    df.groupby("ArrivalDateMonth")["IsCanceled"].mean().reindex(MONTH_ORDER)
)
fig3, ax3 = plt.subplots(figsize=(8, 3.5))
ax3.bar(month_rate.index, month_rate.values, color="#55A868")
ax3.set_ylabel("Cancellation rate")
ax3.set_ylim(0, 1)
ax3.tick_params(axis="x", rotation=45)
show_fig(fig3)

rate_bar("DepositType", "Cancellation rate by deposit type")
rate_bar("MarketSegment", "Cancellation rate by market segment")
rate_bar("CustomerType", "Cancellation rate by customer type")
rate_bar("TotalOfSpecialRequests", "Cancellation rate by number of special requests")

# ---------- 12. ADR plots ----------
st.header("12. ADR (price per night)")

st.subheader("ADR distribution")
adr = df["ADR"]
fig_adr, ax_adr = plt.subplots(figsize=(7, 3.5))
ax_adr.hist(adr[(adr >= 0) & (adr <= 500)], bins=50, color="#8172B2")
ax_adr.set_xlabel("ADR")
ax_adr.set_ylabel("Number of bookings")
show_fig(fig_adr)
st.caption(
    f"Median ADR is {adr.median():.0f}; the mean is {adr.mean():.0f}. "
    "Values below 0 or above 500 are left out of the plot "
    "(see the unusual values table)."
)

st.subheader("Average ADR by arrival month")
adr_month = df.groupby("ArrivalDateMonth")["ADR"].mean().reindex(MONTH_ORDER)
fig_am, ax_am = plt.subplots(figsize=(8, 3.5))
ax_am.bar(adr_month.index, adr_month.values, color="#8172B2")
ax_am.set_ylabel("Average ADR")
ax_am.tick_params(axis="x", rotation=45)
show_fig(fig_am)
st.caption(
    f"Highest average ADR: {adr_month.idxmax()} ({adr_month.max():.0f}). "
    f"Lowest: {adr_month.idxmin()} ({adr_month.min():.0f})."
)

st.subheader("Average ADR by customer type")
adr_cust = df.groupby("CustomerType")["ADR"].mean().sort_values()
fig_ac, ax_ac = plt.subplots(figsize=(6, 3))
ax_ac.bar(adr_cust.index, adr_cust.values, color="#8172B2")
ax_ac.set_ylabel("Average ADR")
ax_ac.tick_params(axis="x", rotation=30)
show_fig(fig_ac)

# ---------- 13. Correlations ----------
st.header("13. Correlation with the two targets")
corr_all = df.select_dtypes("number").drop(columns=ID_COLUMNS, errors="ignore").corr()
fig_c, (ax_c1, ax_c2) = plt.subplots(1, 2, figsize=(11, 5))
for ax, target, color in [(ax_c1, "IsCanceled", "#C44E52"), (ax_c2, "ADR", "#8172B2")]:
    c = corr_all[target].drop(target).sort_values()
    ax.barh(c.index, c.values, color=color)
    ax.set_title(f"Correlation with {target}")
plt.tight_layout()
show_fig(fig_c)
st.caption("Pearson correlation on numeric columns only. It shows linear relationships, not causes.")

# ---------- 14. Leakage audit ----------
st.header("14. Leakage audit")
st.write(
    "Leakage means a feature carries information that would not exist at the "
    "moment the prediction is made. We assume both predictions are made when "
    "the booking is created, so anything recorded later, or derived from the "
    "outcome, is removed from the features."
)

st.subheader("Evidence: ReservationStatus gives the answer away")
st.dataframe(
    pd.crosstab(df["ReservationStatus"], df["IsCanceled"]),
    use_container_width=True,
)
st.caption(
    "Each status maps to exactly one value of IsCanceled, so it would give the "
    "answer away."
)



# ----- Classification -----
st.subheader("Classification (IsCanceled)")
st.info("Prediction point: when the booking is created, before any later change, room assignment or status update.")
class_leak = pd.DataFrame(
    [
        ("IsCanceled", "Target", "The target itself. It describes the booking outcome."),
        ("ReservationStatus", "Direct", "Final status of the booking (Canceled, Check-Out, No-Show), so it contains the outcome."),
        ("ReservationStatusDate", "Direct", "Date the last status was set. It can reveal what happened after the booking."),
        ("AssignedRoomType", "Indirect (timing)", "The room assigned after the booking, not the one reserved. It is not known at booking time. Removed without being used."),
        ("BookingChanges", "Indirect (timing)", "Changes happen after the booking is created. Cancellation rate by number of changes was examined first."),
        ("DaysInWaitingList", "Indirect (timing)", "Waiting-list information may not exist when the booking is created. Most bookings have 0 days; groups of 0, 1-30, 31-90 and over 90 days were compared first."),
        ("ADR", "Indirect (conservative)", "The price of the stay is treated as potentially leaking for a booking-time prediction. Raw, capped, log1p and zero-flag versions were compared first; the is_free_stay flag was removed as well."),
        ("RequiredCarParkingSpaces", "Indirect (potential)", "Removed as a potential indirect leakage risk after a cross-tabulation, chi-square test and correlation with IsCanceled."),
    ],
    columns=["Removed column", "Type", "Why"],
)
st.table(class_leak)



# ----- Regression -----
st.subheader("Regression (ADR)")
st.info("Prediction point: when the booking is created, before the rate can change through amendments or the stay itself.")
reg_leak = pd.DataFrame(
    [
        ("ADR", "The target itself. It is what we predict, so it can never be a feature."),
        ("IsCanceled", "Booking outcome, known only after the booking ends. It is also tied to the price paid (for example, deposit rules)."),
        ("ReservationStatus", "Final status of the booking, which is only known after the stay or cancellation."),
        ("ReservationStatusDate", "Date the last status was set, which comes from after the booking."),
        ("AssignedRoomType", "The room actually given can differ from the room reserved, and it affects the price. ReservedRoomType is known at booking and is kept."),
        ("BookingChanges", "Amendments to dates, room or meal after booking can change the rate, so ADR itself influences this column."),
        ("DaysInWaitingList", "Only known once the booking has been processed, not at booking time."),
    ],
    columns=["Removed column", "Why"],
)
st.table(reg_leak)
st.caption(
    "Features kept for regression are the ones fixed when the booking is made: "
    "arrival date, lead time, nights, guests, meal, country, market segment, "
    "distribution channel, reserved room type, deposit type, customer type, "
    "agent and company. TotalOfSpecialRequests and RequiredCarParkingSpaces can "
    "be added after booking, so the team should decide whether they fit the "
    "prediction point."
)



show_fig(fig3)

rate_bar("DepositType", "Cancellation rate by deposit type")
rate_bar("MarketSegment", "Cancellation rate by market segment")
rate_bar("CustomerType", "Cancellation rate by customer type")
rate_bar("TotalOfSpecialRequests", "Cancellation rate by number of special requests")

# ---------- 12. ADR plots ----------
st.header("12. ADR (price per night)")

st.subheader("ADR distribution")
adr = df["ADR"]
fig_adr, ax_adr = plt.subplots(figsize=(7, 3.5))
ax_adr.hist(adr[(adr >= 0) & (adr <= 500)], bins=50, color="#8172B2")
ax_adr.set_xlabel("ADR")
ax_adr.set_ylabel("Number of bookings")
show_fig(fig_adr)
st.caption(
    f"Median ADR is {adr.median():.0f}; the mean is {adr.mean():.0f}. "
    "Values below 0 or above 500 are left out of the plot "
    "(see the unusual values table)."
)

st.subheader("Average ADR by arrival month")
adr_month = df.groupby("ArrivalDateMonth")["ADR"].mean().reindex(MONTH_ORDER)
fig_am, ax_am = plt.subplots(figsize=(8, 3.5))
ax_am.bar(adr_month.index, adr_month.values, color="#8172B2")
ax_am.set_ylabel("Average ADR")
ax_am.tick_params(axis="x", rotation=45)
show_fig(fig_am)
st.caption(
    f"Highest average ADR: {adr_month.idxmax()} ({adr_month.max():.0f}). "
    f"Lowest: {adr_month.idxmin()} ({adr_month.min():.0f})."
)

st.subheader("Average ADR by customer type")
adr_cust = df.groupby("CustomerType")["ADR"].mean().sort_values()
fig_ac, ax_ac = plt.subplots(figsize=(6, 3))
ax_ac.bar(adr_cust.index, adr_cust.values, color="#8172B2")
ax_ac.set_ylabel("Average ADR")
ax_ac.tick_params(axis="x", rotation=30)
show_fig(fig_ac)

# ---------- 13. Correlations ----------
st.header("13. Correlation with the two targets")
corr_all = df.select_dtypes("number").drop(columns=ID_COLUMNS, errors="ignore").corr()
fig_c, (ax_c1, ax_c2) = plt.subplots(1, 2, figsize=(11, 5))
for ax, target, color in [(ax_c1, "IsCanceled", "#C44E52"), (ax_c2, "ADR", "#8172B2")]:
    c = corr_all[target].drop(target).sort_values()
    ax.barh(c.index, c.values, color=color)
    ax.set_title(f"Correlation with {target}")
plt.tight_layout()
show_fig(fig_c)
st.caption("Pearson correlation on numeric columns only. It shows linear relationships, not causes.")

# ---------- 14. Leakage audit ----------
st.header("14. Leakage audit")
st.write(
    "Leakage means a feature carries information that would not exist at the "
    "moment the prediction is made. We assume both predictions are made when "
    "the booking is created, so anything recorded later, or derived from the "
    "outcome, is removed from the features."
)

st.subheader("Evidence: ReservationStatus gives the answer away")
st.dataframe(
    pd.crosstab(df["ReservationStatus"], df["IsCanceled"]),
    use_container_width=True,
)
st.caption(
    "Each status maps to exactly one value of IsCanceled, so it would give the "
    "answer away."
)



# ----- Classification -----
st.subheader("Classification (IsCanceled)")
st.info("Prediction point: when the booking is created, before any later change, room assignment or status update.")
class_leak = pd.DataFrame(
    [
        ("IsCanceled", "Target", "The target itself. It describes the booking outcome."),
        ("ReservationStatus", "Direct", "Final status of the booking (Canceled, Check-Out, No-Show), so it contains the outcome."),
        ("ReservationStatusDate", "Direct", "Date the last status was set. It can reveal what happened after the booking."),
        ("AssignedRoomType", "Indirect (timing)", "The room assigned after the booking, not the one reserved. It is not known at booking time. Removed without being used."),
        ("BookingChanges", "Indirect (timing)", "Changes happen after the booking is created. Cancellation rate by number of changes was examined first."),
        ("DaysInWaitingList", "Indirect (timing)", "Waiting-list information may not exist when the booking is created. Most bookings have 0 days; groups of 0, 1-30, 31-90 and over 90 days were compared first."),
        ("ADR", "Indirect (conservative)", "The price of the stay is treated as potentially leaking for a booking-time prediction. Raw, capped, log1p and zero-flag versions were compared first; the is_free_stay flag was removed as well."),
        ("RequiredCarParkingSpaces", "Indirect (potential)", "Removed as a potential indirect leakage risk after a cross-tabulation, chi-square test and correlation with IsCanceled."),
    ],
    columns=["Removed column", "Type", "Why"],
)
st.table(class_leak)



# ----- Regression -----
st.subheader("Regression (ADR)")
st.info("Prediction point: when the booking is created, before the rate can change through amendments or the stay itself.")
reg_leak = pd.DataFrame(
    [
        ("ADR", "The target itself. It is what we predict, so it can never be a feature."),
        ("IsCanceled", "Booking outcome, known only after the booking ends. It is also tied to the price paid (for example, deposit rules)."),
        ("ReservationStatus", "Final status of the booking, which is only known after the stay or cancellation."),
        ("ReservationStatusDate", "Date the last status was set, which comes from after the booking."),
        ("AssignedRoomType", "The room actually given can differ from the room reserved, and it affects the price. ReservedRoomType is known at booking and is kept."),
        ("BookingChanges", "Amendments to dates, room or meal after booking can change the rate, so ADR itself influences this column."),
        ("DaysInWaitingList", "Only known once the booking has been processed, not at booking time."),
    ],
    columns=["Removed column", "Why"],
)
st.table(reg_leak)
st.caption(
    "Features kept for regression are the ones fixed when the booking is made: "
    "arrival date, lead time, nights, guests, meal, country, market segment, "
    "distribution channel, reserved room type, deposit type, customer type, "
    "agent and company. TotalOfSpecialRequests and RequiredCarParkingSpaces can "
    "be added after booking, so the team should decide whether they fit the "
    "prediction point."
)


