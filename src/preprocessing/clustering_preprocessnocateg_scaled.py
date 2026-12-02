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

# Data Cleaning
for col in df.select_dtypes(include=["object", "string"]).columns: # strip whitespace from string columns
    df[col] = df[col].str.strip() 
df = df.replace(r'^\s*$', pd.NA, regex=True) # replace empty strings with NaN
df = df.replace(['NULL', 'Undefined'], pd.NA)
 
print(df.isnull().sum()) #concluded no effect of cleaning on the number of missing values in each column
print(df.nunique()) #

df = df.dropna(subset=['Children', 'Country']).copy()


before = len(df)

df = df[df['Adults'] != 0].copy()

after = len(df)

print("Rows removed:", before - after)
print("Rows remaining:", after) # try without

zero_nights = (
    (df['StaysInWeekendNights'] == 0) &
    (df['StaysInWeekNights'] == 0)
).sum()

print("Number of bookings with zero nights:", zero_nights)
percentage = (zero_nights / len(df)) * 100
print(f"Percentage: {percentage:.2f}%")

df = df[
    (df['StaysInWeekendNights'] != 0) |
    (df['StaysInWeekNights'] != 0)
].copy()

print("Remaining rows:", len(df))

#removing duplicate rows 
df = df.drop_duplicates().copy()

print("Remaining rows:", len(df)) 
#try removing it at the end


# Find categorical columns
categorical_cols = df.select_dtypes(include=['object', 'str', 'category']).columns

print("Categorical columns:", categorical_cols.tolist())

# Drop them
df = df.drop(columns=categorical_cols)

print("\nRemaining columns:", df.shape[1])
print(df.columns.tolist())

df['TotalNights'] = (
    df['StaysInWeekendNights'] + df['StaysInWeekNights']
)

print(df['TotalNights'].describe())

df['LeadTime_log'] = np.log1p(df['LeadTime'])

# Drop original column
df = df.drop(columns=['LeadTime'])

print(df['LeadTime_log'].describe())

df['TotalGuests'] = (
    df['Adults'] + df['Children'] + df['Babies']
)
#df['IsSolo'] = (df['TotalGuests'] == 1).astype(int)

df = df.drop(columns=[
    'IsCanceled',#
     #'LeadTime',
    'ArrivalDateYear',#try
    'ArrivalDateWeekNumber',
    'ArrivalDateDayOfMonth',
    'StaysInWeekendNights',#try
    'StaysInWeekNights', #try
    'Adults', 
    'Children', 
    'Babies', 
    #'IsRepeatedGuest',#try
    #'PreviousCancellations', #try
    'PreviousBookingsNotCanceled', 
    'BookingChanges',#try 
    'DaysInWaitingList',
    #'ADR', #try
    'RequiredCarParkingSpaces'
     
])

print("Remaining columns:", df.shape[1])
print(df.columns.tolist())

#EDA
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

from sklearn.preprocessing import StandardScaler

# Scale all numeric feature columns to mean 0, std 1.
# (IsCanceled was already dropped earlier, so every column here is a feature.)
scaler = StandardScaler()
df[df.columns] = scaler.fit_transform(df)

print("Scaled data shape:", df.shape)
print(df.describe().round(2))


df.to_csv("preprocessednocategscaled3.csv", index=False)
print("Saved successfully!")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())
