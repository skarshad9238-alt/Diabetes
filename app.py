import joblib
import pandas as pd
import streamlit as st

from train_model import train_and_save

st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺", layout="centered")


@st.cache_resource
def load_model():
    """Load the saved model and test it on one row of data. If the file is
    missing, or was saved with a different scikit-learn version and fails,
    retrain the model from diabetes.csv instead."""
    sample = pd.read_csv("diabetes.csv").drop("Outcome", axis=1).head(1)
    try:
        model = joblib.load("model.pkl")
        model.predict_proba(sample)  # check the model really works
        return model
    except Exception:
        return train_and_save()


model = load_model()

st.title("🩺 Diabetes Prediction System")
st.write(
    "This app uses a **Logistic Regression** model trained on the Pima Indians "
    "Diabetes dataset. Enter the patient's details and click **Predict**."
)

with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1, step=1)
        glucose = st.number_input("Glucose (mg/dL)", min_value=0.0, max_value=300.0, value=120.0)
        blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0.0, max_value=200.0, value=70.0)
        skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0.0, max_value=100.0, value=20.0)

    with col2:
        insulin = st.number_input("Insulin (mu U/ml)", min_value=0.0, max_value=900.0, value=80.0)
        bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=30, step=1)

    st.caption("Leave a value at 0 if it is unknown (Glucose, Blood Pressure, Skin Thickness, "
               "Insulin, BMI). The model fills it in with a typical value.")
    submitted = st.form_submit_button("Predict")

if submitted:
    input_df = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": dpf,
        "Age": age,
    }])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.subheader("Result")
    if prediction == 1:
        st.error(f"⚠️ Higher likelihood of diabetes ({probability:.1%})")
    else:
        st.success(f"✅ Lower likelihood of diabetes ({probability:.1%})")

    st.progress(float(probability), text=f"Predicted probability of diabetes: {probability:.1%}")
    st.caption("This is an educational project, not a medical diagnosis.")

with st.expander("About the model"):
    st.markdown(
        """
- **Algorithm:** Logistic Regression (scikit-learn)
- **Preprocessing:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are treated as missing
  and replaced with the median, then all features are standardised.
- **Performance (5-fold cross-validation):** about 77% accuracy, ROC-AUC about 0.84
- **Most important features:** Glucose, BMI, Pregnancies, Diabetes Pedigree Function
        """
    )
