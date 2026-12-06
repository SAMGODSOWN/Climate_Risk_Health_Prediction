
from pathlib import Path
from datetime import date

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# 1. Application configuration and saved model
# ---------------------------------------------------------

st.set_page_config(
    page_title="Climate-Sensitive Mortality Classification",
    page_icon="🌍",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "final_histgradientboosting_pipeline.joblib"
)

REFERENCE_THRESHOLD = 0.50

@st.cache_resource
def load_model():
    """Load the verified final modelling pipeline."""
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
except Exception as error:
    st.error(f"Unable to load the saved model: {error}")
    st.stop()


# ---------------------------------------------------------
# 2. Application introduction
# ---------------------------------------------------------

st.title("🌍 Climate-Sensitive Mortality Classification")

st.markdown(
    """
    This application uses a trained machine-learning model to classify
    a **historical mortality record** as climate-sensitive or
    not climate-sensitive, based on the record characteristics supplied.

    Enter the available demographic, temporal, climate, and geographical
    information below.
    """
)

st.warning(
    """
    **Research limitation:** This is a retrospective classification
    demonstration, not a clinical tool or a prediction of future deaths.
    Chronological validation showed substantially weaker performance
    than random and location-grouped validation. The displayed model
    score is not established as a calibrated probability for future cases.
    """
)


# ---------------------------------------------------------
# 3. Input form
# ---------------------------------------------------------

st.header("Record information")

with st.form("mortality_record_form"):

    st.subheader("Demographic and temporal information")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Age at death (years)",
            min_value=0,
            max_value=110,
            value=3,
            step=1,
            help="Enter 0 if the recorded age is zero. Its meaning should follow the source record."
        )

    with col2:
        gender = st.selectbox(
            "Gender",
            options=["Female", "Male"]
        )

    with col3:
        zone = st.selectbox(
            "Zone",
            options=["Rural", "Peri_urban"]
        )

    death_date = st.date_input(
        "Date of death",
        value=date(2018, 1, 1),
        min_value=date(2007, 10, 2),
        max_value=date(2022, 12, 13),
        help="The model was trained on records dated from October 2007 to December 2022."
    )

    st.caption(
        "Year, quarter, and cyclical month features are calculated automatically."
    )

    st.divider()
    st.subheader("Climate measurements")

    col1, col2 = st.columns(2)

    with col1:
        avg_temperature = st.number_input(
            "Average temperature (°C)",
            min_value=-20.0,
            max_value=60.0,
            value=22.067,
            step=0.1,
            format="%.3f"
        )

        max_temperature = st.number_input(
            "Maximum temperature (°C)",
            min_value=-20.0,
            max_value=70.0,
            value=26.207,
            step=0.1,
            format="%.3f"
        )

    with col2:
        min_temperature = st.number_input(
            "Minimum temperature (°C)",
            min_value=-30.0,
            max_value=60.0,
            value=18.514,
            step=0.1,
            format="%.3f"
        )

        precipitation = st.number_input(
            "Precipitation",
            min_value=0.0,
            max_value=500.0,
            value=1.520,
            step=0.1,
            format="%.3f",
            help="Use the same measurement unit and definition as the source dataset."
        )

    st.caption(
        "Enter climate measurements from the source record. "
        "The application does not retrieve climate data automatically."
    )

    st.divider()
    st.subheader("Geographical information")

    col1, col2 = st.columns(2)

    with col1:
        latitude = st.number_input(
            "Latitude",
            min_value=-90.0,
            max_value=90.0,
            value=0.592,
            step=0.001,
            format="%.6f"
        )

    with col2:
        longitude = st.number_input(
            "Longitude",
            min_value=-180.0,
            max_value=180.0,
            value=33.484,
            step=0.001,
            format="%.6f"
        )

    location = st.text_input(
        "Location name",
        value="Nakavule A, Iganga, Uganda",
        help="Use the location spelling and wording found in the original dataset where possible."
    )

    st.caption(
        "Location is a categorical model feature. Unseen location names "
        "are accepted by the pipeline but may not contribute a recognised "
        "location category to the model."
    )

    submitted = st.form_submit_button(
        "Classify historical record",
        type="primary",
        use_container_width=True
    )


# ---------------------------------------------------------
# 4. Validate inputs and generate classification
# ---------------------------------------------------------

if submitted:

    # Check that the supplied temperature measurements are consistent.
    if not (
        min_temperature <= avg_temperature <= max_temperature
    ):
        st.error(
            "Temperature values are inconsistent. "
            "They must satisfy: minimum ≤ average ≤ maximum."
        )
        st.stop()

    if not location.strip():
        st.error("Please enter a location name.")
        st.stop()

    # Reproduce the temporal feature engineering used during training.
    death_timestamp = pd.Timestamp(death_date)

    death_year = death_timestamp.year
    death_quarter = death_timestamp.quarter

    month_sin = np.sin(
        2 * np.pi * death_timestamp.month / 12
    )

    month_cos = np.cos(
        2 * np.pi * death_timestamp.month / 12
    )

    # Construct the model input using the exact training feature names.
    input_record = pd.DataFrame(
        [{
            "age": age,
            "gender": gender,
            "zone": zone,
            "death_year": death_year,
            "death_quarter": death_quarter,
            "month_sin": month_sin,
            "month_cos": month_cos,
            "avg_temperature": avg_temperature,
            "max_temperature": max_temperature,
            "min_temperature": min_temperature,
            "precipitation": precipitation,
            "latitude": latitude,
            "longitude": longitude,
            "location": location.strip()
        }]
    )

    try:
        # Obtain the model's class-1 score and threshold-based prediction.
        probabilities = model.predict_proba(input_record)[0]
        class_labels = list(model.named_steps["classifier"].classes_)

        positive_class_index = class_labels.index(1)
        class_1_score = float(probabilities[positive_class_index])

        predicted_class = int(
            class_1_score >= REFERENCE_THRESHOLD
        )

    except Exception as error:
        st.error(f"Classification failed: {error}")
        st.stop()

    # Display the result.
    st.divider()
    st.header("Classification result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Model score for class 1",
            f"{class_1_score:.1%}"
        )

    with col2:
        st.metric(
            "Reference decision threshold",
            f"{REFERENCE_THRESHOLD:.0%}"
        )

    if predicted_class == 1:
        st.success(
            "**Model classification: Climate-sensitive (Class 1)**"
        )
    else:
        st.info(
            "**Model classification: Not climate-sensitive (Class 0)**"
        )

    st.caption(
        "The classification uses a reference threshold of 0.50. "
        "This threshold was not optimised for an operational decision."
    )

    with st.expander("View model input details"):
        st.dataframe(input_record, use_container_width=True)

    st.caption(
        "This output describes the model's classification of the supplied "
        "record. It does not establish causation, clinical status, or "
        "individual future mortality risk."
    )


# ---------------------------------------------------------
# 5. Model information
# ---------------------------------------------------------

with st.expander("About the model and its limitations"):

    st.markdown(
        """
        **Model:** HistGradientBoostingClassifier

        **Input features:** 14

        **Training records:** 3,146

        **Reference threshold:** 0.50

        **Target classes:**
        - Class 0: Not climate-sensitive
        - Class 1: Climate-sensitive

        **Important validation finding:**

        Location-grouped validation produced a PR-AUC of approximately
        0.888, while chronological holdout validation produced a
        PR-AUC of approximately 0.630. This difference indicates
        substantial temporal generalisation limitations.

        The target-label construction criteria were not available for
        independent verification. Model associations must therefore
        not be interpreted as causal explanations.
        """
    )
