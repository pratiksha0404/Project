import streamlit as st
import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

# Configuration

st.set_page_config(
    page_title="Liver Disease Prediction",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Liver Disease Prediction App")
st.write("Predict liver disease category using blood test parameters")

# Preprocessing data:

@st.cache_data
def load_data():
    df = pd.read_csv("Dataset-620.csv", sep=";")
    df.columns = df.columns.str.strip().str.lower()
    df = df.apply(lambda x: x.str.strip() if x.dtype == "object" else x)
    df.replace(["NA", "na", "Na", "NA ", " NA", ""], np.nan, inplace=True)

    numeric_cols = df.columns.drop(["category", "sex"])
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col].fillna(df[col].median(), inplace=True)

    return df

df = load_data()


# Encoding

le_sex = LabelEncoder()
df["sex"] = le_sex.fit_transform(df["sex"])

le_target = LabelEncoder()
df["category"] = le_target.fit_transform(df["category"])

X = df.drop("category", axis=1)
y = df["category"]

# Scaling:

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Training model (gradient boosting):

model = GradientBoostingClassifier()
model.fit(X_scaled, y)

# Input (users):

st.subheader("🔢 Enter Patient Details")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 0, 100, 40)
    sex = st.selectbox("Sex", ["f", "m"])
    albumin = st.number_input("Albumin", 0.0)
    alkaline_phosphatase = st.number_input("Alkaline Phosphatase", 0.0)
    alt = st.number_input("ALT (Alanine Aminotransferase)", 0.0)
    ast = st.number_input("AST (Aspartate Aminotransferase)", 0.0)

with col2:
    bilirubin = st.number_input("Bilirubin", 0.0)
    cholinesterase = st.number_input("Cholinesterase", 0.0)
    cholesterol = st.number_input("Cholesterol", 0.0)
    creatinina = st.number_input("Creatinine", 0.0)
    ggt = st.number_input("GGT", 0.0)
    protein = st.number_input("Protein", 0.0)

# Encode sex
sex_encoded = le_sex.transform([sex])[0]

input_data = np.array([[age, sex_encoded, albumin,
                        alkaline_phosphatase, alt, ast,
                        bilirubin, cholinesterase, cholesterol,
                        creatinina, ggt, protein]])

input_scaled = scaler.transform(input_data)

# Prediction

if st.button("🔍 Predict Disease"):
    prediction = model.predict(input_scaled)
    disease = le_target.inverse_transform(prediction)[0]

    st.success(f"🧾 **Predicted Disease Category:** {disease.upper()}")

# Display:

st.markdown("---")
st.markdown("📌 **Model Used:** Gradient Boosting Classifier")
st.markdown("📊 **Dataset:** Liver Disease Dataset (615 records)")
