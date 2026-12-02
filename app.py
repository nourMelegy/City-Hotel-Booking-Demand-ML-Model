import streamlit as st

# 1. Page settings (must be the first Streamlit command)
st.set_page_config(
    page_title="City Hotel Booking ML Model",
    page_icon="🏨",
    layout="wide",
)

# 2. Title and short description
st.title(" City Hotel Booking Demand")
st.subheader("Regression, Classification and Clustering")

st.write(
    """
    This app is an end-to-end machine learning project.
    It used the **City Hotel** dataset with **79,330 bookings**.
    Built three models to answer three questions:
    """
)

# 3. The three tasks, side by side
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("###  Regression")
    st.write("Predict the **ADR** (average daily rate) of a booking.")

with col2:
    st.markdown("###  Classification")
    st.write("Predict if a booking will be **canceled**.")

with col3:
    st.markdown("###  Clustering")
    st.write("Find natural **groups of bookings** (customer segments).")

st.divider()

# 4. What each page does
st.header("What each page does")
st.markdown(
    """
    - **Data Analysis**: shows the dataset, missing values and plots.
    - **Model Comparison**: baseline vs tuned results, best settings,
      confusion matrix, ROC / PR curves, and clustering results.
    - **Predict**: enter a booking and get an ADR prediction and a
      cancellation prediction.

    Use the **menu on the left** to move between pages.
    """
)

st.divider()

# 5. Team
st.header("Team")
st.markdown(
    """
    - Member 1 Natalie David
    - Member 2 Nour Mostafa
    - Member 3 Laila Tarek
    - Member 4 Heba Hassan
    - Member 5 Malak Moustafa
    - Member 6 Doaa Shaker
    """
)

st.info(
    "Models are loaded from saved files in the `artifacts/` folder. "
)

def highlight_best_model(df, metric):
    if metric not in df.columns:
        return df

    # Find the row with the highest value in the selected metric
    best_index = df[metric].idxmax()

    def bold_best(row):
        if row.name == best_index:
            return ["font-weight: bold"] * len(row)
        return [""] * len(row)

    return df.style.apply(bold_best, axis=1)