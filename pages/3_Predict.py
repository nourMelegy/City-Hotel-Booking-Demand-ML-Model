import streamlit as st

from src.classification.common import DEPLOYED_MODEL
from src.classification.evaluate import model_label, trained_models
from src.inference.classification_predict import _load, predict_cancellation

# regression helpers: if the regression files are missing, only the regression tab
# shows a message, and the classification tab keeps working
try:
    from src.inference.predict_regression import (
        load_input_spec, model_error, predict_adr)
    REGRESSION_IMPORT_ERROR = None
except Exception as e:
    REGRESSION_IMPORT_ERROR = e

st.title("Predict For Cancellation & ADR")

# one tab per task
tab_class, tab_reg = st.tabs(
    ["IsCanceled?-Classification", "ADR-Regression"])


# ---------------- regression tab ----------------


def regression_tab():
    st.subheader("What ADR (average daily rate) will this booking have?")
    st.write("Fill in the booking details known when the booking is made.")

    if REGRESSION_IMPORT_ERROR is not None:
        st.error("The regression code could not be loaded: "
                 f"{REGRESSION_IMPORT_ERROR}")
        return

    try:
        spec = load_input_spec()
    except FileNotFoundError:
        st.error("Regression model files not found. Run: "
                 "python -m src.regression.build_pipeline")
        return

    def choose(label, field, default):
        options = spec[field]["values"]
        i = options.index(default) if default in options else 0
        return st.selectbox(label, options, index=i)

    years = list(range(spec["ArrivalDateYear"]["min"],
                       spec["ArrivalDateYear"]["max"] + 1))

    with st.form("regression_form"):
        col1, col2 = st.columns(2)

        with col1:
            lead_time = st.number_input(
                "Days between booking and arrival",
                spec["LeadTime"]["min"], spec["LeadTime"]["max"], 60)
            year = st.selectbox("Arrival year", years, index=len(years) - 1)
            month = st.selectbox(
                "Arrival month", spec["ArrivalDateMonth"]["values"], index=6)
            week_number = st.number_input(
                "Arrival week number",
                spec["ArrivalDateWeekNumber"]["min"],
                spec["ArrivalDateWeekNumber"]["max"], 28)
            weekend_nights = st.number_input(
                "Weekend nights (Sat/Sun)",
                0, spec["StaysInWeekendNights"]["max"], 1)
            week_nights = st.number_input(
                "Week nights (Mon-Fri)",
                0, spec["StaysInWeekNights"]["max"], 2)
            adults = st.number_input("Adults", 1, spec["Adults"]["max"], 2)
            children = st.number_input(
                "Children", 0, spec["Children"]["max"], 0)
            special_requests = st.slider(
                "Special requests", 0, spec["TotalOfSpecialRequests"]["max"], 0)

        with col2:
            meal = choose("Meal", "Meal", "BB")
            country = choose("Country", "Country", "PRT")
            segment = choose("Market segment", "MarketSegment", "Online TA")
            room = choose("Reserved room type", "ReservedRoomType", "A")
            deposit = choose("Deposit type", "DepositType", "No Deposit")
            customer = choose("Customer type", "CustomerType", "Transient")
            agent = choose("Agent ID", "Agent", "9")
            parking = st.checkbox("Needs a parking space")
            prev_cancel = st.number_input(
                "Previous bookings the guest canceled",
                0, spec["PreviousCancellations"]["max"], 0)
            prev_ok = st.number_input(
                "Previous bookings the guest did NOT cancel",
                0, spec["PreviousBookingsNotCanceled"]["max"], 0)

        submitted = st.form_submit_button("Predict")

    if submitted:
        booking = {
            "LeadTime": int(lead_time),
            "ArrivalDateYear": int(year),
            "ArrivalDateMonth": month,
            "ArrivalDateWeekNumber": int(week_number),
            "StaysInWeekendNights": int(weekend_nights),
            "StaysInWeekNights": int(week_nights),
            "Adults": int(adults),
            "Children": int(children),
            "Meal": meal,
            "Country": country,
            "MarketSegment": segment,
            "ReservedRoomType": room,
            "DepositType": deposit,
            "Agent": agent,
            "CustomerType": customer,
            "RequiredCarParkingSpaces": int(parking),
            "TotalOfSpecialRequests": int(special_requests),
            "PreviousCancellations": int(prev_cancel),
            "PreviousBookingsNotCanceled": int(prev_ok),
        }
        try:
            result = predict_adr(booking)
        except ValueError as e:
            st.error(str(e))
        else:
            st.metric("Predicted ADR (average daily rate per night)",
                      f"{result['adr']:.2f}")
            error = model_error()
            if error:
                st.caption(
                    f"Model: {error['model']} | on unseen bookings the prediction "
                    f"is typically off by about {error['mae']:.1f} (MAE), "
                    f"RMSE {error['rmse']:.1f}")


with tab_reg:
    regression_tab()

# ---------------- classification tab ----------------
with tab_class:
    st.subheader("Will this booking be canceled?")
    st.write("Fill in the booking details known when the booking is made.")

    # the agent list comes from the saved model, so we only offer agents it knows
    # only offer models that were trained (their .joblib file exists)
    trained = trained_models()
    if not trained:
        st.error("No trained model found. Run: "
                 "python main.py train --task classification --model ensemble")
        st.stop()

    default_i = trained.index(
        DEPLOYED_MODEL) if DEPLOYED_MODEL in trained else 0
    model_key = st.selectbox(
        "Model", trained, index=default_i, format_func=model_label)
    
    _, meta = _load(model_key)
    agents = meta["known_agents"]
    agent_default = agents.index("9") if "9" in agents else 0

    months = ["January", "February", "March", "April", "May", "June", "July",
              "August", "September", "October", "November", "December"]
    countries = ["PRT", "GBR", "FRA", "ESP", "DEU", "ITA", "IRL", "BEL", "BRA",
                 "NLD", "USA", "CHE", "AUT", "CHN", "Other"]

    with st.form("booking_form"):
        # two columns so the form is not too long
        col1, col2 = st.columns(2)

        with col1:
            lead_time = st.number_input(
                "Days between booking and arrival", 0, 700, 60)
            month_name = st.selectbox("Arrival month", months, index=6)
            weekend_nights = st.number_input(
                "Weekend nights (Sat/Sun)", 0, 20, 1)
            week_nights = st.number_input("Week nights (Mon-Fri)", 0, 40, 2)
            adults = st.number_input("Adults", 1, 10, 2)
            children = st.number_input("Children", 0, 10, 0)
            babies = st.number_input("Babies", 0, 10, 0)
            special_requests = st.slider("Special requests", 0, 5, 0)

        with col2:
            meal = st.selectbox("Meal", ["BB", "HB", "FB", "SC"])
            country = st.selectbox("Country", countries)
            market_segment = st.selectbox(
                "Market segment",
                ["Online TA", "Offline TA/TO", "Direct", "Corporate",
                 "Groups", "Complementary", "Aviation"])
            deposit_type = st.selectbox(
                "Deposit type", ["No Deposit", "Non Refund", "Refundable"])
            customer_type = st.selectbox(
                "Customer type", ["Transient", "Transient-Party", "Contract", "Group"])
            agent = st.selectbox("Agent ID", agents, index=agent_default)
            has_company = st.checkbox("Booked through a company")
            prev_not_canceled = st.number_input(
                "Previous bookings the guest did NOT cancel", 0, 100, 0)

        submitted = st.form_submit_button("Predict")

    if submitted:
        booking = {
            "lead_time": int(lead_time),
            "arrival_month": months.index(month_name) + 1,   # January -> 1
            "weekend_nights": int(weekend_nights),
            "week_nights": int(week_nights),
            "adults": int(adults),
            "children": int(children),
            "babies": int(babies),
            "meal": meal,
            "country": country,
            "market_segment": market_segment,
            "deposit_type": deposit_type,
            "agent": agent,
            "has_company": int(has_company),
            "customer_type": customer_type,
            "special_requests": int(special_requests),
            "previous_bookings_not_canceled": int(prev_not_canceled),
        }
        try:
            result = predict_cancellation(booking, model_key)
        except ValueError as e:
            st.error(str(e))
        else:
            if result["will_cancel"]:
                st.error(f"**{result['label']}**")
            else:
                st.success(f"**{result['label']}**")
            st.metric("Probability of cancellation",
                      f"{result['probability']:.1%}")
            st.progress(min(result["probability"], 1.0))
            st.caption(
                f"Model: {result['model']} | decision threshold: {result['threshold']:.2f}")
            for note in result["notes"]:
                st.warning(note)

