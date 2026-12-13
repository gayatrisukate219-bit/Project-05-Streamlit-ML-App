import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸", layout="centered")

MODEL_PATH = Path(__file__).with_name("iris_decision_tree.joblib")

@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)

st.title("🌸 Iris Species Prediction App")
st.write(
    "Adjust the flower measurements using the sliders. "
    "The trained Decision Tree model will predict the Iris species."
)

try:
    artifact = load_artifact()
except FileNotFoundError:
    st.error("Model file not found. Run `python train_model.py` in the project folder, then restart the app.")
    st.stop()

model = artifact["model"]
feature_names = artifact["feature_names"]
target_names = artifact["target_names"]
ranges = artifact["feature_ranges"]
defaults = artifact["feature_defaults"]

st.subheader("Enter flower measurements")
values = {}
left, right = st.columns(2)

for i, feature in enumerate(feature_names):
    low, high = ranges[feature]
    default = defaults[feature]
    # Choose a practical slider step for each measurement.
    step = 0.1
    column = left if i % 2 == 0 else right
    with column:
        values[feature] = st.slider(
            feature.replace(" (cm)", "").title() + " (cm)",
            min_value=float(low),
            max_value=float(high),
            value=float(default),
            step=step,
            help=f"Observed range in training data: {low:.1f} to {high:.1f} cm"
        )

input_frame = pd.DataFrame([[values[name] for name in feature_names]], columns=feature_names)

if st.button("Predict Iris Species", type="primary", use_container_width=True):
    prediction = int(model.predict(input_frame)[0])
    probabilities = model.predict_proba(input_frame)[0]
    predicted_name = target_names[prediction]

    st.success(f"Predicted species: **{predicted_name.title()}**")
    st.subheader("Prediction confidence")
    confidence_df = pd.DataFrame({
        "Species": [name.title() for name in target_names],
        "Model probability": probabilities
    }).sort_values("Model probability", ascending=False)
    st.bar_chart(confidence_df.set_index("Species"))
    st.caption(
        "Probabilities are the model's estimated class probabilities, "
        "not a guarantee that the prediction is correct."
    )

with st.expander("View current input values"):
    st.dataframe(input_frame, use_container_width=True)

st.divider()
st.caption("Demo project using Scikit-Learn's built-in Iris dataset and a Decision Tree Classifier.")
