from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

#Path to data/H2.csv, built from this file's location
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "H2.csv"

MONTH_ORDER = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


@st.cache_data
def load_data():
    """Read the CSV once. Streamlit remembers the result (cache)."""
    return pd.read_csv(DATA_PATH)


st.title("Data Analysis")
st.write("A first look at the City Hotel dataset.")

df = load_data()

# ---------- 1. Basic info ----------
st.header("1. Basic information")

c1, c2, c3 = st.columns(3)
c1.metric("Rows", f"{df.shape[0]:,}")
c2.metric("Columns", df.shape[1])
c3.metric("Cancellation rate", f"{df['IsCanceled'].mean():.1%}")

st.subheader("First 10 rows")
st.dataframe(df.head(10), use_container_width=True)

# ---------- 2. Column types ----------
st.header("2. Column types")
types_df = pd.DataFrame(
    {"column": df.columns, "type": df.dtypes.astype(str).values}
)
st.dataframe(types_df, use_container_width=True, hide_index=True)

# ---------- 3. Missing values ----------
st.header("3. Missing values")
missing = df.isna().sum()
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
        "Agent and Company contain the text NULL in the file. "
        "It means 'no agent' or 'no company', so it is read as missing."
    )

# ---------- 4. Summary statistics ----------
st.header("4. Summary statistics")
st.dataframe(df.describe().T, use_container_width=True)

# ---------- 5. Plots ----------
st.header("5. Plots")

# Plot 1: how many bookings were canceled
st.subheader("Canceled vs not canceled")
counts = df["IsCanceled"].value_counts().sort_index()
fig1, ax1 = plt.subplots(figsize=(4, 2.5))
ax1.bar(["Not canceled (0)", "Canceled (1)"], counts.values,
        color=["#4C72B0", "#C44E52"])
ax1.set_ylabel("Number of bookings")
for i, v in enumerate(counts.values):
    ax1.text(i, v, f"{v:,}\n({v / len(df):.1%})", ha="center", va="bottom")
ax1.set_ylim(0, counts.max() * 1.2)
st.pyplot(fig1)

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
st.pyplot(fig2)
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
st.pyplot(fig3)