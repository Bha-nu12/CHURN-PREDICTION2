import streamlit as st
import pandas as pd
import numpy as np
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Load the model and data
model = joblib.load('churn_model.pkl')
df = pd.read_csv('telco.csv')

# Ensure the dataset has the columns we need
if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    df['TotalCharges'] = df['TotalCharges'].astype(float)

df['Churn'] = df['Churn'].astype(str)

# Initialize encoders and scalers (need to fit on training data, but for demo, we'll hardcode mappings)
# Note: In production, save and load the fitted encoders/scalers

# Categorical mappings (based on typical telco data)
categorical_mappings = {
    'gender': {'Female': 0, 'Male': 1},
    'Partner': {'No': 0, 'Yes': 1},
    'Dependents': {'No': 0, 'Yes': 1},
    'PhoneService': {'No': 0, 'Yes': 1},
    'MultipleLines': {'No': 0, 'No phone service': 1, 'Yes': 2},
    'InternetService': {'DSL': 0, 'Fiber optic': 1, 'No': 2},
    'OnlineSecurity': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'OnlineBackup': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'DeviceProtection': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'TechSupport': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'StreamingTV': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'StreamingMovies': {'No': 0, 'No internet service': 1, 'Yes': 2},
    'Contract': {'Month-to-month': 0, 'One year': 1, 'Two year': 2},
    'PaperlessBilling': {'No': 0, 'Yes': 1},
    'PaymentMethod': {'Bank transfer (automatic)': 0, 'Credit card (automatic)': 1, 'Electronic check': 2, 'Mailed check': 3}
}

# For scaling, we'll use approximate means and stds (in production, save the scaler)
# tenure: mean ~32, std ~24
# MonthlyCharges: mean ~64, std ~30
# TotalCharges: mean ~2283, std ~2266
scaler_means = [32.0, 64.0, 2283.0]
scaler_stds = [24.0, 30.0, 2266.0]

st.title("Telco Customer Churn Prediction")

st.write("Enter customer details to predict churn probability:")

# Input fields
gender = st.selectbox("Gender", ["Female", "Male"])
senior_citizen = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["No", "Yes"])
dependents = st.selectbox("Dependents", ["No", "Yes"])
tenure = st.slider("Tenure (months)", 0, 72, 12)
phone_service = st.selectbox("Phone Service", ["No", "Yes"])
multiple_lines = st.selectbox("Multiple Lines", ["No", "No phone service", "Yes"])
internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
online_security = st.selectbox("Online Security", ["No", "No internet service", "Yes"])
online_backup = st.selectbox("Online Backup", ["No", "No internet service", "Yes"])
device_protection = st.selectbox("Device Protection", ["No", "No internet service", "Yes"])
tech_support = st.selectbox("Tech Support", ["No", "No internet service", "Yes"])
streaming_tv = st.selectbox("Streaming TV", ["No", "No internet service", "Yes"])
streaming_movies = st.selectbox("Streaming Movies", ["No", "No internet service", "Yes"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
payment_method = st.selectbox("Payment Method", ["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"])
monthly_charges = st.slider("Monthly Charges", 18.0, 118.0, 64.0)
total_charges = st.slider("Total Charges", 18.0, 8684.0, 2283.0)

if st.button("Predict Churn"):
    # Prepare input data
    input_data = {
        'gender': categorical_mappings['gender'][gender],
        'SeniorCitizen': senior_citizen,
        'Partner': categorical_mappings['Partner'][partner],
        'Dependents': categorical_mappings['Dependents'][dependents],
        'tenure': tenure,
        'PhoneService': categorical_mappings['PhoneService'][phone_service],
        'MultipleLines': categorical_mappings['MultipleLines'][multiple_lines],
        'InternetService': categorical_mappings['InternetService'][internet_service],
        'OnlineSecurity': categorical_mappings['OnlineSecurity'][online_security],
        'OnlineBackup': categorical_mappings['OnlineBackup'][online_backup],
        'DeviceProtection': categorical_mappings['DeviceProtection'][device_protection],
        'TechSupport': categorical_mappings['TechSupport'][tech_support],
        'StreamingTV': categorical_mappings['StreamingTV'][streaming_tv],
        'StreamingMovies': categorical_mappings['StreamingMovies'][streaming_movies],
        'Contract': categorical_mappings['Contract'][contract],
        'PaperlessBilling': categorical_mappings['PaperlessBilling'][paperless_billing],
        'PaymentMethod': categorical_mappings['PaymentMethod'][payment_method],
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }
    
    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])
    
    # Scale numerical features
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    for i, col in enumerate(numerical_cols):
        input_df[col] = (input_df[col] - scaler_means[i]) / scaler_stds[i]
    
    # Predict
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)[0][1]
    
    st.subheader("Prediction Result")
    st.write(f"**Churn Prediction:** {'Yes' if prediction[0] == 1 else 'No'}")
    st.write(f"**Churn Probability:** {prediction_proba:.2f}")
    
    if prediction[0] == 1:
        st.error("High risk of churn!")
    else:
        st.success("Low risk of churn.")

    # Build explanation text
    reasons = []
    if contract == 'Month-to-month':
        reasons.append("The customer is on a month-to-month contract, which typically increases churn risk.")
    else:
        reasons.append("A longer contract usually reduces churn risk.")
    if paperless_billing == 'Yes':
        reasons.append("Paperless billing customers tend to churn more often than those with mailed billing.")
    if internet_service == 'Fiber optic':
        reasons.append("Fiber optic service customers have higher churn rates in the dataset.")
    if online_security == 'No' and internet_service != 'No':
        reasons.append("No online security is often associated with higher churn among internet users.")
    if monthly_charges > 80:
        reasons.append("Higher monthly charges increase churn probability.")
    if tenure < 12:
        reasons.append("Short tenure suggests the customer is still new and more likely to leave.")
    if payment_method == 'Electronic check':
        reasons.append("Electronic check is one of the payment methods with higher churn rates.")
    if prediction[0] == 0:
        reasons.append("The customer profile matches lower-risk groups in the training data.")
    
    st.subheader("Why this result came out this way")
    for reason in reasons:
        st.write(f"- {reason}")

    st.subheader("Churn Visualizations")
    fig, axes = plt.subplots(3, 2, figsize=(14, 16))
    sns.countplot(data=df, x='Churn', ax=axes[0, 0])
    axes[0, 0].set_title('Overall Churn Distribution')

    contract_order = ['Month-to-month', 'One year', 'Two year']
    sns.countplot(data=df, x='Contract', hue='Churn', order=contract_order, ax=axes[0, 1])
    axes[0, 1].set_title('Churn by Contract Type')
    axes[0, 1].legend(title='Churn')

    payment_order = ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)']
    sns.countplot(data=df, x='PaymentMethod', hue='Churn', order=payment_order, ax=axes[1, 0])
    axes[1, 0].set_title('Churn by Payment Method')
    axes[1, 0].tick_params(axis='x', rotation=25)
    axes[1, 0].legend(title='Churn')

    internet_order = ['DSL', 'Fiber optic', 'No']
    sns.countplot(data=df, x='InternetService', hue='Churn', order=internet_order, ax=axes[1, 1])
    axes[1, 1].set_title('Churn by Internet Service')
    axes[1, 1].legend(title='Churn')

    sns.boxplot(data=df, x='Churn', y='tenure', ax=axes[2, 0])
    axes[2, 0].set_title('Tenure by Churn')

    sns.boxplot(data=df, x='Churn', y='MonthlyCharges', ax=axes[2, 1])
    axes[2, 1].set_title('Monthly Charges by Churn')

    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("""
    **Visualization insights:**
    - Customers on month-to-month contracts and using electronic check payment are more likely to churn.
    - Fiber optic customers churn more often than DSL or no internet service.
    - Short-tenure customers and those with higher monthly charges are at greater risk.
    - The dataset shows a strong relationship between service type and churn behavior.
    """)