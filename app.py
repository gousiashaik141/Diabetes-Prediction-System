import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title=" Diabetes Prediction Dashboard",
    page_icon="🧬",
    layout="wide"
)

# =====================================================
# ADVANCED CUSTOM CSS (EXPO LEVEL)
# =====================================================
st.markdown("""
<style>

.stApp {
    background: linear-gradient(-45deg, #0f2027, #203a43, #2c5364);
    background-size: 400% 400%;
    animation: gradientBG 15s ease infinite;
    color: white;
}

@keyframes gradientBG {
    0% {background-position: 0% 50%;}
    50% {background-position: 100% 50%;}
    100% {background-position: 0% 50%;}
}

.main-title {
    text-align:center;
    font-size:50px;
    font-weight:bold;
    background: -webkit-linear-gradient(#00c6ff, #0072ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.sub-title {
    text-align:center;
    font-size:20px;
    color:#dddddd;
    margin-bottom:30px;
}

.card {
    background: rgba(255,255,255,0.08);
    padding:25px;
    border-radius:20px;
    backdrop-filter: blur(15px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.37);
    margin-bottom:20px;
}

.stButton>button {
    background: linear-gradient(90deg, #ff00cc, #333399);
    color:white;
    font-size:20px;
    border-radius:30px;
    height:3em;
    width:100%;
    border:none;
    transition:0.4s;
}

.stButton>button:hover {
    transform: scale(1.05);
    background: linear-gradient(90deg, #00c6ff, #0072ff);
}

div[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    padding:20px;
    border-radius:15px;
    text-align:center;
    backdrop-filter: blur(10px);
    box-shadow:0px 4px 20px rgba(0,0,0,0.4);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#141E30,#243B55);
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# TITLE
# =====================================================
st.markdown('<div class="main-title">🧬 Diabetes Prediction Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Advanced Machine Learning Health Risk Assessment System</div>', unsafe_allow_html=True)

# =====================================================
# DATASET (UNCHANGED MODEL)
# =====================================================
data = pd.DataFrame({
    "Pregnancies": [6, 1, 8, 1, 0, 5, 3, 10, 2, 4],
    "Glucose": [148, 85, 183, 89, 137, 116, 78, 115, 197, 110],
    "BloodPressure": [72, 66, 64, 66, 40, 74, 50, 0, 70, 92],
    "SkinThickness": [35, 29, 0, 23, 35, 0, 32, 0, 45, 0],
    "Insulin": [0, 0, 0, 94, 168, 0, 88, 0, 543, 0],
    "BMI": [33.6, 26.6, 23.3, 28.1, 43.1, 25.6, 31.0, 35.3, 30.5, 27.4],
    "DiabetesPedigreeFunction": [0.627, 0.351, 0.672, 0.167,
                                 2.288, 0.201, 0.248, 0.134,
                                 0.158, 0.721],
    "Age": [50, 31, 32, 21, 33, 30, 26, 29, 53, 41],
    "Outcome": [1, 0, 1, 0, 1, 0, 0, 1, 1, 0]
})

# =====================================================
# PREPROCESSING (UNCHANGED)
# =====================================================
X = data.drop("Outcome", axis=1)
y = data["Outcome"]

zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in zero_cols:
    X[col] = X[col].replace(0, X[col].median())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# =====================================================
# MODEL (UNCHANGED)
# =====================================================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# =====================================================
# SIDEBAR INPUT
# =====================================================
st.sidebar.header("🧑‍⚕️ Patient Details")

pregnancies = st.sidebar.number_input("Pregnancies", 0, 20, 2)
glucose = st.sidebar.number_input("Glucose Level", 50, 300, 120)
bp = st.sidebar.number_input("Blood Pressure", 30, 200, 70)
skin = st.sidebar.number_input("Skin Thickness", 0, 100, 20)
insulin = st.sidebar.number_input("Insulin Level", 0, 900, 80)
bmi = st.sidebar.number_input("BMI", 10.0, 60.0, 25.0)
dpf = st.sidebar.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
age = st.sidebar.number_input("Age", 10, 100, 30)

# =====================================================
# PREDICTION
# =====================================================
input_data = np.array([[pregnancies, glucose, bp, skin,
                        insulin, bmi, dpf, age]])

input_scaled = scaler.transform(input_data)
prediction = model.predict(input_scaled)
probability = model.predict_proba(input_scaled)

st.markdown("## 🔮 Prediction Analysis")

if st.button("🚀 Analyze Patient Risk"):

    with st.spinner("Analyzing medical parameters..."):
        time.sleep(1.5)

    if prediction[0] == 1:
        st.markdown("""
        <div class="card" style="background: linear-gradient(90deg,#ff416c,#ff4b2b);">
        <h2 style="text-align:center;">⚠️ HIGH DIABETES RISK DETECTED</h2>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card" style="background: linear-gradient(90deg,#00b09b,#96c93d);">
        <h2 style="text-align:center;">✅ LOW DIABETES RISK</h2>
        </div>
        """, unsafe_allow_html=True)

    st.progress(float(probability[0][1]))
    st.write(f"### Diabetes Probability: {probability[0][1]*100:.2f}%")
    st.write(f"### Non-Diabetes Probability: {probability[0][0]*100:.2f}%")

# =====================================================
# MODEL PERFORMANCE
# =====================================================
st.markdown("## 📊 Model Performance Metrics")

y_pred = model.predict(X_test)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Accuracy", f"{accuracy_score(y_test, y_pred)*100:.2f}%")
col2.metric("Precision", f"{precision_score(y_test, y_pred)*100:.2f}%")
col3.metric("Recall", f"{recall_score(y_test, y_pred)*100:.2f}%")
col4.metric("F1 Score", f"{f1_score(y_test, y_pred)*100:.2f}%")

# =====================================================
# CONFUSION MATRIX
# =====================================================
st.markdown("## 📌 Confusion Matrix Visualization")

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(4,3))
sns.heatmap(cm, annot=True, fmt='d', cmap="magma",
            xticklabels=["No Diabetes", "Diabetes"],
            yticklabels=["No Diabetes", "Diabetes"])
plt.xlabel("Predicted")
plt.ylabel("Actual")

st.pyplot(fig)

# =====================================================
# FOOTER
# =====================================================
st.markdown("---")
st.markdown("### 💡 Project Information")
st.markdown("**Project Title:** Exploring Diabetes Indicators Utilizing Machine Learning")
st.markdown("**Algorithm Used:** Logistic Regression")
st.markdown("**Platform:** Python + Streamlit")
