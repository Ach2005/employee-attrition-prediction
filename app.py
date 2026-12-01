import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Employee Attrition Predictor", page_icon="📉")

# Load the saved model, scaler, column list and default values
artifacts = joblib.load("attrition_model.pkl")
model = artifacts["model"]
scaler = artifacts["scaler"]
columns = artifacts["columns"]
defaults = artifacts["defaults"]

st.title("Employee Attrition Predictor")
st.write("Enter an employee's details to estimate the chance that they will leave the company.")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 60, 35)
    monthly_income = st.number_input("Monthly Income", 1000, 20000, 5000, step=500)
    overtime = st.selectbox("Works Overtime?", ["No", "Yes"])
    department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
    job_role = st.selectbox("Job Role", [
        "Sales Executive", "Research Scientist", "Laboratory Technician", "Manufacturing Director",
        "Healthcare Representative", "Manager", "Sales Representative", "Research Director",
        "Human Resources"])
    marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])

with col2:
    travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    job_sat = st.slider("Job Satisfaction (1=Low, 4=High)", 1, 4, 3)
    env_sat = st.slider("Environment Satisfaction (1=Low, 4=High)", 1, 4, 3)
    total_years = st.slider("Total Working Years", 0, 40, 8)
    since_promo = st.slider("Years Since Last Promotion", 0, 15, 1)
    distance = st.slider("Distance From Home (km)", 1, 29, 9)

if st.button("Predict"):
    # Start from typical (median) values for every column, then fill in what the user entered
    row = dict(defaults)
    row["Age"] = age
    row["MonthlyIncome"] = monthly_income
    row["OverTime"] = 1 if overtime == "Yes" else 0
    row["JobSatisfaction"] = job_sat
    row["EnvironmentSatisfaction"] = env_sat
    row["TotalWorkingYears"] = total_years
    row["YearsSinceLastPromotion"] = since_promo
    row["DistanceFromHome"] = distance

    # One-hot columns: reset the group to 0, then switch on the chosen category
    for prefix, value in [("BusinessTravel", travel), ("Department", department),
                          ("JobRole", job_role), ("MaritalStatus", marital)]:
        for c in columns:
            if c.startswith(prefix + "_"):
                row[c] = 0.0
        key = f"{prefix}_{value}"
        if key in row:
            row[key] = 1.0

    X_new = pd.DataFrame([row])[columns]
    prob = model.predict_proba(scaler.transform(X_new))[0][1]

    st.subheader(f"Chance of leaving: {prob * 100:.1f}%")
    st.progress(min(float(prob), 1.0))
    if prob >= 0.5:
        st.error("High risk: this employee is likely to leave.")
    elif prob >= 0.25:
        st.warning("Medium risk: worth keeping an eye on.")
    else:
        st.success("Low risk: this employee is likely to stay.")

    st.caption("Fields not shown here are filled with typical values from the dataset, so this is an estimate.")