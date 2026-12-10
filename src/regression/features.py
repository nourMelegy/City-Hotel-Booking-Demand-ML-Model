"""Raw booking columns -> the 33 features the regression model was trained on.

Same rules as the preprocessing notebook, written as a scikit-learn
transformer so it can live INSIDE the saved pipeline.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import TargetEncoder

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "H2.csv"

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
MEALS = ["BB", "FB", "HB", "SC"]
SEGMENT_TIER = {"Complementary": 0, "Corporate": 1, "Groups": 1,
                "Offline TA/TO": 2, "Aviation": 2, "Direct": 3, "Online TA": 3}
ROOM_TIER = {"A": 0, "B": 0, "C": 0, "D": 1, "E": 2, "F": 2, "G": 3}

# the 19 raw columns the Streamlit form must collect
RAW_COLUMNS = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children",
    "Meal", "Country", "MarketSegment", "ReservedRoomType", "DepositType",
    "Agent", "CustomerType", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests", "PreviousCancellations",
    "PreviousBookingsNotCanceled",
]

# the 33 model features (April and the year 2015 are the dropped baselines).
# ArrivalDateWeekNumber is kept (Dec 9 decision): the preprocessing notebook
# dropped it, but the REGpreprocessingReport files the models were trained
# on keep it, so the pipeline must use it too. It is appended at the end
# to minimise reordering of the original 32 features.
FEATURE_COLUMNS = (
    ["Adults", "Children", "ReservedRoomType", "TotalOfSpecialRequests",
     "log_lead", "TotalNights", "ArrivalYear_2016", "ArrivalYear_2017"]
    + [f"ArrivalMonth_{m}" for m in MONTHS if m != "April"]
    + [f"Meal_{m}" for m in MEALS]
    + ["is_local", "market_segment_tier", "has_previous_cancellations",
       "has_previous_bookings_not_canceled", "DepositType_Non Refund",
       "DepositType_Refundable", "Agent_te", "is_group_or_party",
       "requirePark", "ArrivalDateWeekNumber"]
)


class RegressionFeatures(BaseEstimator, TransformerMixin):
    """Raw booking columns in, the 33 model features out."""

    def __init__(self, random_state=42):
        self.random_state = random_state

    @staticmethod
    def _agent(X):
        s = X["Agent"].astype(str).str.strip()
        bad = X["Agent"].isna() | s.str.upper().isin(["", "NAN", "NONE", "NULL"])
        return s.mask(bad, "No Agent").to_frame("Agent_clean")

    @staticmethod
    def _basic(X):
        out = pd.DataFrame(index=X.index)
        # missing/infinite children -> 0 (the notebook used the train median, which is 0)
        children = (pd.to_numeric(X["Children"], errors="coerce")
                    .replace([np.inf, -np.inf], np.nan).fillna(0))
        out["Adults"] = X["Adults"]
        out["Children"] = children
        out["ReservedRoomType"] = (
            X["ReservedRoomType"].astype(str).str.strip().map(ROOM_TIER))
        out["TotalOfSpecialRequests"] = X["TotalOfSpecialRequests"]
        out["log_lead"] = np.log1p(X["LeadTime"].astype(float))
        out["TotalNights"] = X["StaysInWeekendNights"] + X["StaysInWeekNights"]
        # TotalNights is weekend nights + week nights. The two column
        # names look almost identical: StaysInWeekendNights vs
        # StaysInWeekNights. Do not "fix" this to weekend + weekend.
        # WeekNumber is passed through as-is (1-53, KEEP decision Dec 9).
        out["ArrivalDateWeekNumber"] = (
            pd.to_numeric(X["ArrivalDateWeekNumber"], errors="coerce")
            .fillna(0).astype(int))
        for year in (2016, 2017):
            out[f"ArrivalYear_{year}"] = (X["ArrivalDateYear"] == year).astype(int)
        for month in MONTHS:
            if month != "April":
                out[f"ArrivalMonth_{month}"] = (
                    X["ArrivalDateMonth"] == month).astype(int)
        for meal in MEALS:
            out[f"Meal_{meal}"] = (
                X["Meal"].astype(str).str.strip() == meal).astype(int)
        out["is_local"] = (X["Country"] == "PRT").astype(int)
        segment = X["MarketSegment"].replace("Undefined", "Online TA").fillna("Online TA")
        out["market_segment_tier"] = segment.map(SEGMENT_TIER)
        out["has_previous_cancellations"] = (X["PreviousCancellations"] > 0).astype(int)
        out["has_previous_bookings_not_canceled"] = (
            X["PreviousBookingsNotCanceled"] > 0).astype(int)
        # DepositType values in H2.csv have trailing spaces
        # ("Non Refund     "), so strip before comparing. Without the
        # strip, both features were always 0 (exact match found 0 rows).
        deposit = X["DepositType"].astype(str).str.strip()
        out["DepositType_Non Refund"] = (deposit == "Non Refund").astype(int)
        out["DepositType_Refundable"] = (deposit == "Refundable").astype(int)
        ct = X["CustomerType"].astype(str).str.strip().str.lower()
        out["is_group_or_party"] = (
            ct.isin({"group", "transient-party", "transient party", "party"})
            | ct.str.contains("party", na=False)).astype(int)
        out["requirePark"] = (X["RequiredCarParkingSpaces"] > 0).astype(int)
        return out

    def fit_transform(self, X, y=None):
        # TARGET encoding: training rows use cross-fitting, so a row never
        # sees its own target (this is what the notebook did too)
        out = self._basic(X)
        self.te_ = TargetEncoder(
            cv=KFold(n_splits=5, shuffle=True, random_state=self.random_state))
        out["Agent_te"] = self.te_.fit_transform(self._agent(X), y).ravel()
        return out[FEATURE_COLUMNS]

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def transform(self, X):
        out = self._basic(X)
        out["Agent_te"] = self.te_.transform(self._agent(X)).ravel()
        return out[FEATURE_COLUMNS]


def load_raw_split(data_path=DATA_PATH):
    """Raw train/test rows, using the same split and row filters as the notebook."""
    df = pd.read_csv(data_path).drop_duplicates().reset_index(drop=True)
    df = df.replace(r"^\s*$", pd.NA, regex=True)
    X = df.drop(columns=["ADR", "IsCanceled", "AssignedRoomType", "BookingChanges",
                         "ReservationStatus", "ReservationStatusDate",
                         "DaysInWaitingList"])
    y = df["ADR"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    # Match src/preprocessing/regpreprocessingrep.py (final version):
    # Children missing -> 0 (fill, do not drop), Adults == 0 dropped in
    # BOTH train and test, zero-night rows dropped in both, 5400 outlier
    # dropped in train only. This gives train 42,256 / test 10,567,
    # exactly the REGpreprocessingReport files.
    outlier = ((X_train["ReservedRoomType"].astype(str).str.strip() == "A")
               & (y_train == 5400))
    keep = (((X_train["StaysInWeekendNights"] + X_train["StaysInWeekNights"]) > 0)
            & (X_train["Adults"] > 0) & ~outlier)
    X_train, y_train = X_train[keep], y_train[keep]

    # test: zero-night rows and zero-adult rows are removed
    keep = (((X_test["StaysInWeekendNights"] + X_test["StaysInWeekNights"]) > 0)
            & (X_test["Adults"] > 0))
    X_test, y_test = X_test[keep], y_test[keep]
    return X_train, X_test, y_train, y_test