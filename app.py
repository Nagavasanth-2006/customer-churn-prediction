import streamlit as st
import pandas as pd
import numpy as np
import joblib

model = joblib.load('churn_model.pkl')
scaler = joblib.load('scaler.pkl')
feature_names = joblib.load('feature_names.pkl')

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📡",
    layout="wide"
)

st.title("📡 Customer Churn Prediction System")
st.markdown("### Telecom Customer Retention Intelligence")
st.markdown("---")

page = st.sidebar.selectbox(
    "Navigate",
    ["Home", "Predict Customer", "Early Warning System", "Model Insights"]
)

# ============================================================
# PAGE 1: HOME DASHBOARD
# ============================================================
if page == "Home":
    st.header("Churn Risk Dashboard")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Customers", "7,043")
    with col2:
        st.metric("Churn Rate", "26.54%", delta="-2.1%")
    with col3:
        st.metric("ROC-AUC Score", "0.8437")
    with col4:
        st.metric("Churn Recall", "72%")

    st.markdown("---")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.error("High Risk Customers: 246")
        st.markdown("Immediate action needed")
    with col2:
        st.warning("Medium Risk Customers: 351")
        st.markdown("Monitor closely")
    with col3:
        st.success("Low Risk Customers: 812")
        st.markdown("Loyal customers")

    st.markdown("---")
    st.subheader("Key Findings")
    st.markdown("""
    - Customers on **month-to-month contracts** churn 14x more
    - **New customers** (tenure < 6 months) are at highest risk
    - **Fiber optic** internet users show higher churn rates
    - Our engineered feature **ChargesPerTenure** ranked 5th in importance
    - Customers paying **more than $89.85/month** are high spenders at risk
    """)

    st.markdown("---")
    st.subheader("How It Works")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.info("1. Enter customer details")
    with col2:
        st.info("2. Model analyzes 28 features")
    with col3:
        st.info("3. Predicts churn probability")
    with col4:
        st.info("4. Assigns risk + CLV priority")

# ============================================================
# PAGE 2: PREDICT CUSTOMER
# ============================================================
elif page == "Predict Customer":
    st.header("Predict Customer Churn")
    st.markdown("Fill in the customer details below:")
    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Personal Info")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Has Partner", ["No", "Yes"])
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.subheader("Services")
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox("Multiple Lines", ["No", "Yes"])
        internet = st.selectbox("Internet Service",
                                ["Fiber optic", "DSL", "No"])
        security = st.selectbox("Online Security", ["No", "Yes"])
        backup = st.selectbox("Online Backup", ["No", "Yes"])
        protection = st.selectbox("Device Protection", ["No", "Yes"])
        tech = st.selectbox("Tech Support", ["No", "Yes"])
        tv = st.selectbox("Streaming TV", ["No", "Yes"])
        movies = st.selectbox("Streaming Movies", ["No", "Yes"])

    with col3:
        st.subheader("Billing")
        contract = st.selectbox("Contract Type",
                                ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox("Payment Method", [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ])
        monthly = st.number_input("Monthly Charges ($)", 0.0, 150.0, 65.0)
        total = st.number_input("Total Charges ($)", 0.0, 10000.0,
                                float(monthly * tenure))

    st.markdown("---")
    predict_btn = st.button("Predict Churn", type="primary")

    if predict_btn:
        input_dict = {
            'gender': 1 if gender == 'Male' else 0,
            'SeniorCitizen': 1 if senior == 'Yes' else 0,
            'Partner': 1 if partner == 'Yes' else 0,
            'Dependents': 1 if dependents == 'Yes' else 0,
            'tenure': tenure,
            'PhoneService': 1 if phone == 'Yes' else 0,
            'MultipleLines': 1 if multiple == 'Yes' else 0,
            'OnlineSecurity': 1 if security == 'Yes' else 0,
            'OnlineBackup': 1 if backup == 'Yes' else 0,
            'DeviceProtection': 1 if protection == 'Yes' else 0,
            'TechSupport': 1 if tech == 'Yes' else 0,
            'StreamingTV': 1 if tv == 'Yes' else 0,
            'StreamingMovies': 1 if movies == 'Yes' else 0,
            'PaperlessBilling': 1 if paperless == 'Yes' else 0,
            'MonthlyCharges': monthly,
            'TotalCharges': total,
            'InternetService_Fiber optic': 1 if internet == 'Fiber optic' else 0,
            'InternetService_No': 1 if internet == 'No' else 0,
            'Contract_One year': 1 if contract == 'One year' else 0,
            'Contract_Two year': 1 if contract == 'Two year' else 0,
            'PaymentMethod_Credit card (automatic)': 1 if payment == 'Credit card (automatic)' else 0,
            'PaymentMethod_Electronic check': 1 if payment == 'Electronic check' else 0,
            'PaymentMethod_Mailed check': 1 if payment == 'Mailed check' else 0,
        }

        input_dict['ChargesPerTenure'] = total / (tenure + 1)
        input_dict['IsNewCustomer'] = 1 if tenure < 6 else 0
        services = ['PhoneService', 'MultipleLines', 'OnlineSecurity',
                    'OnlineBackup', 'DeviceProtection', 'TechSupport',
                    'StreamingTV', 'StreamingMovies']
        input_dict['TotalServices'] = sum([input_dict[s] for s in services])
        input_dict['IsHighSpender'] = 1 if monthly > 89.85 else 0
        input_dict['SeniorAlone'] = 1 if (senior == 'Yes' and
                                           partner == 'No' and
                                           dependents == 'No') else 0

        input_df = pd.DataFrame([input_dict])
        input_df = input_df.reindex(columns=feature_names, fill_value=0)

        probability = model.predict_proba(input_df)[0][1]
        prediction = model.predict(input_df)[0]

        # CLV Calculation
        avg_lifespan = 1 / (probability + 0.01)
        clv = monthly * avg_lifespan * 12
        if clv > 3000:
            clv_priority = "Platinum"
        elif clv > 1500:
            clv_priority = "Gold"
        elif clv > 500:
            clv_priority = "Silver"
        else:
            clv_priority = "Bronze"

        # Risk category
        if probability >= 0.7:
            risk = "High Risk"
        elif probability >= 0.4:
            risk = "Medium Risk"
        else:
            risk = "Low Risk"

        st.markdown("---")
        st.subheader("Prediction Results")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            if prediction == 1:
                st.error("Will Churn")
            else:
                st.success("Will Stay")
        with col2:
            st.metric("Churn Probability", f"{probability*100:.1f}%")
        with col3:
            if risk == "High Risk":
                st.error(f"Risk: {risk}")
            elif risk == "Medium Risk":
                st.warning(f"Risk: {risk}")
            else:
                st.success(f"Risk: {risk}")
        with col4:
            st.metric("Customer CLV", f"${clv:.0f}")
            st.markdown(f"Priority: **{clv_priority}**")

        st.markdown("---")
        st.subheader("Retention Strategy")
        if risk == "High Risk" and clv_priority in ["Platinum", "Gold"]:
            st.error("""
            **URGENT — High Value Customer at Risk!**
            - Call within 24 hours personally
            - Offer premium loyalty discount (20-30%)
            - Assign dedicated account manager
            - Offer free service upgrade for 3 months
            """)
        elif risk == "High Risk":
            st.error("""
            **Immediate Action Required!**
            - Call this customer within 48 hours
            - Offer loyalty discount or better plan
            - Send personalized retention offer
            """)
        elif risk == "Medium Risk":
            st.warning("""
            **Monitor This Customer**
            - Send satisfaction survey this week
            - Offer small incentive or bonus data
            - Follow up next month
            """)
        else:
            st.success("""
            **Customer is Loyal**
            - No immediate action needed
            - Consider upselling premium services
            - Reward with loyalty points
            """)

# ============================================================
# PAGE 3: EARLY WARNING SYSTEM
# ============================================================
elif page == "Early Warning System":
    st.header("Early Warning System")
    st.markdown("Identify customers at risk BEFORE they churn")
    st.markdown("---")

    st.subheader("High Risk Warning Signals")

    col1, col2 = st.columns(2)

    with col1:
        st.error("🚨 Critical Warning Signs")
        st.markdown("""
        - Tenure **less than 6 months**
        - **Month-to-month** contract
        - Monthly charges **above $89**
        - **Fiber optic** internet service
        - **No online security** subscribed
        - **Electronic check** payment method
        """)

    with col2:
        st.success("✅ Loyalty Indicators")
        st.markdown("""
        - Tenure **more than 24 months**
        - **Two-year** contract
        - **4 or more** services subscribed
        - Has **partner or dependents**
        - **Auto payment** method
        - Has **tech support** subscribed
        """)

    st.markdown("---")
    st.subheader("Customer Segmentation")

    seg_data = pd.DataFrame({
        'Segment': [
            'New High Spenders',
            'Long Term Loyals',
            'Month-to-Month Risk',
            'Senior Alone',
            'Multi Service Users'
        ],
        'Risk Level': [
            'High Risk',
            'Low Risk',
            'High Risk',
            'Medium Risk',
            'Low Risk'
        ],
        'Description': [
            'Tenure < 6 months AND charges > $89',
            'Tenure > 24 months on long contracts',
            'No contract commitment customers',
            'Senior citizens with no family support',
            'Customers using 5+ services'
        ],
        'Recommended Action': [
            'Call immediately with discount offer',
            'Upsell premium services',
            'Offer contract upgrade incentive',
            'Assign care representative',
            'Reward with loyalty program'
        ]
    })
    st.dataframe(seg_data, use_container_width=True)

    st.markdown("---")
    st.subheader("CLV Priority Matrix")
    st.markdown("""
    | Priority | CLV Range | Action |
    |----------|-----------|--------|
    | Platinum | Above $3000 | Personal call + Premium offer |
    | Gold | $1500 - $3000 | Dedicated manager + Discount |
    | Silver | $500 - $1500 | Email campaign + Small offer |
    | Bronze | Below $500 | Automated retention email |
    """)

# ============================================================
# PAGE 4: MODEL INSIGHTS
# ============================================================
elif page == "Model Insights":
    st.header("Model Performance & Insights")
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Model Comparison")
        results = pd.DataFrame({
            'Model': ['Logistic Regression', 'Decision Tree',
                      'Random Forest', 'LR Balanced', 'RF Balanced'],
            'Accuracy': ['80.91%', '79.42%', '80.34%', '74.45%', '77.36%'],
            'ROC-AUC': [0.8476, 0.8295, 0.8429, 0.8477, 0.8437],
            'Churn Recall': ['0.54', '0.55', '0.52', '0.80', '0.72']
        })
        st.dataframe(results, use_container_width=True)

    with col2:
        st.subheader("Why RF Balanced?")
        st.markdown("""
        - Best balance of Recall and Precision
        - Churn Recall of 72% catches most churners
        - ROC-AUC of 0.84 proves strong performance
        - Handles imbalanced data well
        - class_weight='balanced' applied for fairness
        """)

    st.markdown("---")
    st.subheader("Top Churn Factors")
    factors = pd.DataFrame({
        'Rank': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'Feature': ['tenure', 'TotalCharges', 'MonthlyCharges',
                    'InternetService_Fiber optic', 'ChargesPerTenure',
                    'Contract_Two year', 'PaymentMethod_Electronic check',
                    'IsNewCustomer', 'Contract_One year', 'TotalServices'],
        'Importance': [0.1401, 0.1155, 0.0982, 0.0938, 0.0914,
                       0.0901, 0.0542, 0.0380, 0.0348, 0.0333],
        'Type': ['Original', 'Original', 'Original', 'Original',
                 'Engineered', 'Original', 'Original',
                 'Engineered', 'Original', 'Engineered']
    })
    st.dataframe(factors, use_container_width=True)

    st.markdown("---")
    st.subheader("Key Business Insights")
    st.markdown("""
    1. **Tenure is the strongest predictor** — longer customers are more loyal
    2. **Month-to-month contracts** are the biggest churn driver
    3. **Fiber optic customers** are dissatisfied — investigate service quality
    4. **New customers** need special attention in first 6 months
    5. **3 of our engineered features** appear in top 10 — feature engineering worked!
    """)