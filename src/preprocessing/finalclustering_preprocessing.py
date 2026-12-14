import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("H2.csv")
print("First 5 rows of the dataset:")
display(df.head())
print("Dataset Description:")
print(df.describe())
print("Dataset Information:")
df.info()
print("Number of missing values in each column:")
print(df.isnull().sum())
print("Number of unique values in each column:")
print(df.nunique())

raw = pd.read_csv("H2.csv")

for col in raw.columns:
    vals = raw[col].unique()
    n = len(vals)
    print(f"\n{col} ({n} unique, dtype={raw[col].dtype}):")
    if n <= 30:
        print(sorted(vals, key=str))
    else:
        print(sorted(vals, key=str)[:30], "...")

print("Duplicate rows:", df.duplicated().sum())

for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].str.strip()
df = df.replace(r'^\s*$', pd.NA, regex=True)
df = df.replace(['NULL', 'Undefined'], pd.NA)

print(df.isnull().sum())
print(df.nunique())

print("Duplicate rows:", df.duplicated().sum())

df = df.drop_duplicates().copy()

print("Remaining rows:", len(df))

df = df.dropna(subset=['Children', 'Country']).copy()

before = len(df)

df = df[df['Adults'] != 0].copy()

after = len(df)

print("Rows removed:", before - after)
print("Rows remaining:", after)

for col in df.columns:
    vals = df[col].unique()
    n = len(vals)
    print(f"\n{col} ({n} unique, dtype={df[col].dtype}):")
    if n <= 30:
        print(sorted(vals, key=str))
    else:
        print(sorted(vals, key=str)[:30], "...")

free = df[df["ADR"] == 0].copy()
free["TotalNights"] = free["StaysInWeekendNights"] + free["StaysInWeekNights"]
free["Nights group"] = np.where(free["TotalNights"] == 0, "0 nights", "1+ nights")

print("Bookings with ADR = 0:", len(free), f"({len(free)/len(df)*100:.2f}% of all)")

print(pd.crosstab(free["MarketSegment"], free["Nights group"], margins=True))

df = df[
    (df['StaysInWeekendNights'] != 0) |
    (df['StaysInWeekNights'] != 0)
].copy()

print("Remaining rows:", len(df))

numerical_cols= df.select_dtypes(include=[np.number]).columns.tolist()
print("Numerical columns:", len(numerical_cols))
print("\nNumerical:", numerical_cols)
df[numerical_cols].hist(
    figsize=(18, 15),
    bins=30,
    edgecolor='black'
)

plt.tight_layout()
plt.show()
plt.figure(figsize=(14, 10))

sns.heatmap(
    df[numerical_cols].corr(),
    cmap='coolwarm',
    annot=True,
    fmt='.2f'
)

plt.title('Correlation Heatmap')
plt.show()

numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
print("Numerical columns:", len(numerical_cols))
print("\nNumerical:", numerical_cols)

summary = df[numerical_cols].agg(["mean", "median", "std", "min", "max"]).T.round(2)
display(summary)

ncol = 4
nrow = int(np.ceil(len(numerical_cols) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(20, 4.2 * nrow))
axes = axes.ravel()

for ax, col in zip(axes, numerical_cols):
    s = df[col].dropna()
    ax.hist(s, bins=30, edgecolor="black")
    ax.axvline(s.mean(), color="red", linestyle="--", linewidth=1, label="mean")
    ax.axvline(s.median(), color="green", linestyle="-", linewidth=1, label="median")
    ax.set_title(f"{col}\nmean={s.mean():.2f} | median={s.median():.2f} | std={s.std():.2f}\n"
                 f"min={s.min():.2f} | max={s.max():.2f}", fontsize=9)
    ax.legend(fontsize=7)

for ax in axes[len(numerical_cols):]:
    ax.set_visible(False)

plt.tight_layout()
plt.show()

plt.figure(figsize=(14, 10))
sns.heatmap(df[numerical_cols].corr(), cmap="coolwarm", annot=True, fmt=".2f")
plt.title("Correlation Heatmap")
plt.show()

plt.figure(figsize=(16, 8))

for i, col in enumerate(numerical_cols):
    plt.subplot(
        (len(numerical_cols) + 2) // 3,
        3,
        i + 1
    )
    sns.boxplot(x=df[col])
    plt.title(col)

plt.tight_layout()
plt.show()

categorical_cols = df.select_dtypes(
    include=['object', 'category', 'bool']
).columns.tolist()

print("Categorical columns:", len(categorical_cols))
print("\nCategorical:", categorical_cols)

n_cols = 3
n_rows = (len(categorical_cols) + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 5 * n_rows))

axes = axes.flatten()

for i, col in enumerate(categorical_cols):
    sns.countplot(data=df, x=col, ax=axes[i])
    axes[i].set_title(col)
    axes[i].tick_params(axis='x', rotation=45)

for i in range(len(categorical_cols), len(axes)):
    fig.delaxes(axes[i])

plt.tight_layout()
plt.show()

df['LeadTime_log'] = np.log1p(df['LeadTime'])

df = df.drop(columns=['LeadTime'])

print(df['LeadTime_log'].describe())

df["LeadTime_log"].hist(bins=30, edgecolor="black")
plt.title("LeadTime_log"); plt.xlabel("log(1 + LeadTime)"); plt.ylabel("count")
plt.show()

print(df["Babies"].value_counts().sort_index())
print("\nRows with 9+ babies:", (df["Babies"] >= 9).sum())

before = len(df)
df = df[df["Babies"] < 9].copy()
print("Rows removed:", before - len(df), "| rows remaining:", len(df))

df['TotalGuests'] = (
    df['Adults'] + df['Children'] + df['Babies']
)

df['TotalNights'] = (
    df['StaysInWeekendNights'] + df['StaysInWeekNights']
)

print(df['TotalNights'].describe())

print(df["ADR"].describe())
print("\nLargest ADR values:")
print(df["ADR"].nlargest(5))

before = len(df)
df = df[df["ADR"] < 5000].copy()
print("Rows removed:", before - len(df), "| rows remaining:", len(df))

for col in ["IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled"]:
    print(f"{col}: {(df[col] == 0).mean()*100:.1f}% zeros | max = {df[col].max()}")

history = (df["PreviousBookingsNotCanceled"] + df["PreviousCancellations"]) > 0
print(pd.crosstab(df["IsRepeatedGuest"], history,
                  rownames=["IsRepeatedGuest"], colnames=["Has previous bookings"]))

print(df[["IsRepeatedGuest", "PreviousCancellations", "PreviousBookingsNotCanceled"]].corr().round(2))

df = df.drop(columns=['ArrivalDateYear', 'ArrivalDateWeekNumber', 'ArrivalDateDayOfMonth'])

df = df.drop(columns=['Adults', 'Children', 'Babies'])

df = df.drop(columns=['PreviousBookingsNotCanceled'])

df = df.drop(columns=['BookingChanges', 'DaysInWaitingList'])
df = df.drop(columns=['RequiredCarParkingSpaces'])

df = df.drop(columns=['StaysInWeekendNights', 'StaysInWeekNights'])

print(df.columns.tolist())

validation_cols = ["IsCanceled", "ReservationStatus", "MarketSegment",
                   "CustomerType", "DepositType", "ArrivalDateMonth"]
validation = df[validation_cols].copy()

categorical_cols = df.select_dtypes(include=["object", "str", "category"]).columns
df = df.drop(columns=categorical_cols)
df = df.drop(columns=["IsCanceled"])

print("Remaining columns:", df.shape[1])
print(df.columns.tolist())

df_with_repeated = df.copy()
df = df.drop(columns=["IsRepeatedGuest"])
print("Remaining columns:", df.shape[1], df.columns.tolist())

df = df.drop(columns=["PreviousCancellations"])
print("Remaining columns:", df.shape[1], df.columns.tolist())

from sklearn.preprocessing import StandardScaler

assert len(df) == len(validation) and (df.index == validation.index).all(), "rows don't match!"

scaled = pd.DataFrame(StandardScaler().fit_transform(df), columns=df.columns)
scaled.to_csv("pfinal2.csv", index=False)
print("pfinal2.csv | shape:", scaled.shape, "| columns:", scaled.columns.tolist())

validation.reset_index(drop=True).to_csv("pfinal2validation.csv", index=False)
print("pfinal2validation.csv | shape:", validation.shape)
