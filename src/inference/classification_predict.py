"""Predict if ONE new booking will be canceled
"""
import json

import pandas as pd
from src.classification.common import DEPLOYED_MODEL
from src.classification.evaluate import load_artifact
from functools import lru_cache
from src.classification.ensemble import ensemble_predict_proba

# This list defines the booking information and its default values
# The Streamlit page collects booking details from the user.
# Later, predict_cancellation() uses these defaults to fill in any missing information
QUESTIONS = [
    ("lead_time", "Days between booking and arrival", 60, int),
    ("arrival_month", "Arrival month (1-12)", 7, int),
    ("weekend_nights", "Weekend nights (Sat/Sun)", 1, int),
    ("week_nights", "Week nights (Mon-Fri)", 2, int),
    ("adults", "Adults", 2, int),
    ("children", "Children", 0, int),
    ("babies", "Babies", 0, int),
    ("meal", "Meal (BB, FB, HB, SC)", "BB", str),
    ("country", "Country code (e.g. PRT, GBR, FRA)", "PRT", str),
    ("market_segment", "Market segment (Online TA, Offline TA/TO, Direct, Corporate, Groups, Complementary, Aviation)", "Online TA", str),
    ("deposit_type", "Deposit type (No Deposit, Non Refund, Refundable)", "No Deposit", str),
    ("agent", "Agent ID (or NULL if none)", "9", str),
    ("has_company", "Booked through a company? (0 or 1)", 0, int),
    ("customer_type", "Customer type (Transient, Transient-Party, Contract, Group)", "Transient", str),
    ("special_requests", "Number of special requests", 0, int),
    ("previous_bookings_not_canceled",
     "Previous bookings the guest did NOT cancel", 0, int),
]

# batet2kd el column dah mawgod fel model list of columns wala l2a


def _set(row, column, value, columns):
    if column in columns:
        row[column] = value
        return True
    return False


# turns the booking details into one row with the exact training columns
# bnekhaly el input zy el preprocessed data
def build_row(booking, meta):
    # original feature columns
    columns = meta["feature_columns"]
    row = {c: 0 for c in columns}  # start with all zeros

    nights = booking["weekend_nights"] + booking["week_nights"]
    guests = booking["adults"] + booking["children"] + booking["babies"]
    if booking["adults"] < 1:
        raise ValueError("A booking needs at least 1 adult.")
    if not 1 <= booking["arrival_month"] <= 12:
        raise ValueError("Arrival month must be between 1 and 12.")

    # Assign numerical features
    row["LeadTime"] = booking["lead_time"]
    row["TotalOfSpecialRequests"] = booking["special_requests"]
    row["TotalNights"] = nights
    row["WeekendOrNo"] = int(booking["weekend_nights"] > 0)
    row["IsZeroNights"] = int(nights == 0)
    row["total_guests"] = guests
    row["has_company"] = int(booking["has_company"] > 0)
    row["has_prev_not_canceled"] = int(
        booking["previous_bookings_not_canceled"] > 0)
    # one-hot encoding
    row[f"month_{booking['arrival_month']}"] = 1

    # Handle categorical features using one-hot encoding
    notes = []  # notes: It is a list that stores warnings about input values that the model did not encounter during training
    if not _set(row, f"Meal_{booking['meal']}", 1, columns):
        notes.append(f"meal '{booking['meal']}' was not seen in training")
    if not _set(row, f"MarketSegment_{booking['market_segment']}", 1, columns):
        notes.append(
            f"market segment '{booking['market_segment']}' was not seen in training")
    if not _set(row, f"DepositType_{booking['deposit_type']}", 1, columns):
        notes.append(
            f"deposit type '{booking['deposit_type']}' was not seen in training")

    country = booking["country"].strip().upper()
    if country == "CN":  # the data uses CHN for China
        country = "CHN"
    if not _set(row, f"Country_{country}", 1, columns):
        # if that column doesn't exist, it activates "Country_infrequent_sklearn"
        # Why?
        # During preprocessing, rare countries were grouped together into one category rather than creating a separate feature for every rare country.
        row["Country_infrequent_sklearn"] = 1
        notes.append(
            f"country '{country}' is rare, so it is grouped with other rare countries")

    # Handle customer type
    # drop-first encoding
    customer = booking["customer_type"].strip()
    if customer == "Transient-Party":
        row["CustomerType_Transient_Party"] = 1
    elif customer in ("Contract", "Group"):
        row[f"CustomerType_{customer}"] = 1
    elif customer != "Transient":
        notes.append(f"customer type '{customer}' was not seen in training")

    # Agent stays as text: the saved pipeline target-encodes it itself
    agent = str(booking["agent"]).strip()
    # lw el user dakhal floating point x.0 ba7wlha x bas
    if agent.endswith(".0"):
        agent = agent[:-2]

    row["Agent"] = agent

    # columns in the training order
    return pd.DataFrame([row])[columns], notes


# FOR STREAMLIT

# @lru_cache
# It is a Python decorator that stores the result of a function call so that the same call doesn't need to be executed repeatedly.
@lru_cache(maxsize=None)
def _load(model_key):
    # call load_artifact in evaluate.py
    return load_artifact(model_key)

# Used by the Streamlit page. Returns a dictionary with the result.
# - Booking_dict: The booking details entered by the user.
# - model_key: The model to use. By default, it uses DEPLOYED_MODEL


def predict_cancellation(booking_dict, model_key=DEPLOYED_MODEL):
    # fill any missing fields with the defaults from QUESTIONS
    booking = {}
    for key, _, default, _ in QUESTIONS:
        booking[key] = default

    # If the user provided a value, it replaces the default.
    # If the user didn't provide a value, the default remains
    booking.update(booking_dict)

    pipe, meta = _load(model_key)
    row, notes = build_row(booking, meta)
    if model_key == "ensemble":
        proba = float(
            ensemble_predict_proba(pipe, meta["weights"], row)[0, 1])
    else:
        proba = float(pipe.predict_proba(row)[0, 1])
    will_cancel = proba >= meta["threshold"]

    return {
        "model": meta["label"],
        "probability": round(proba, 4),
        "threshold": meta["threshold"],
        "will_cancel": bool(will_cancel),
        "label": "Will cancel" if will_cancel else "Will not cancel",
        "notes": notes,
    }
