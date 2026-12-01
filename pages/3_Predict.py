import streamlit as st

from src.classification.common import ARTIFACTS, DEPLOYED_MODEL, MODELS
from src.inference.classification_predict import _load, predict_cancellation

st.title("Predict")

# one tab per task
tab_class, tab_reg, tab_clu = st.tabs(
    ["IsCanceled?-Classification", "ADR-Regression", "Clustering"])

with tab_reg:
    st.info("Regression form goes here.")
with tab_clu:
    st.info("Clustering view goes here.")

# ---------------- classification tab ----------------
with tab_class:
    st.subheader("Will this booking be canceled?")
    st.write("Fill in the booking details known when the booking is made.")

    # the agent list comes from the saved model, so we only offer agents it knows
    # only offer models that were trained (their .joblib file exists)
    trained = [k for k in MODELS if (
        ARTIFACTS / f"classification_{k}.joblib").exists()]
    if not trained:
        st.error("No trained model found. Run: "
                 "python main.py train --task classification --model random_forest")
        st.stop()

    default_i = trained.index(
        DEPLOYED_MODEL) if DEPLOYED_MODEL in trained else 0
    model_key = st.selectbox("Model", trained, index=default_i,
                             format_func=lambda k: MODELS[k]["label"])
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
