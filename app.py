# app.py
"""
Streamlit app: Health prediction (Pima Indians Diabetes dataset)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import streamlit as st

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay
)

# -------------------------
# Load dataset
# -------------------------
DATA_FILE = "diabetes.csv"

st.set_page_config(page_title="Health Prediction — Diabetes", layout="wide")
st.title("Health Prediction ML Project — Diabetes Dataset")
st.markdown("Educational demo: EDA → preprocess → train → evaluate → predict. (Not medical advice!)")

df = pd.read_csv(DATA_FILE)

# -------------------------
# EDA
# -------------------------
st.header("Exploratory Data Analysis (EDA)")

st.write("Dataset shape:", df.shape)
st.dataframe(df.head())

st.subheader("Summary Statistics")
st.dataframe(df.describe().T)

st.subheader("Target Distribution (Outcome)")
st.bar_chart(df['Outcome'].value_counts())

st.subheader("Feature Distributions")
num_cols = [c for c in df.columns if c != 'Outcome']
fig, axes = plt.subplots(len(num_cols)//3 + 1, 3, figsize=(15,10))
axes = axes.flatten()
for ax, col in zip(axes, num_cols):
    sns.histplot(df[col], kde=True, ax=ax)
    ax.set_title(col)
for ax in axes[len(num_cols):]:
    fig.delaxes(ax)
st.pyplot(fig)

st.subheader("Correlation Heatmap")
fig, ax = plt.subplots(figsize=(9,7))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
st.pyplot(fig)

# -------------------------
# Preprocessing
# -------------------------
st.header("Preprocessing")

st.write("Replacing 0 values in Glucose, BloodPressure, SkinThickness, Insulin, BMI with NaN, then imputing with median.")

zero_as_nan_cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
for c in zero_as_nan_cols:
    df[c] = df[c].replace(0, np.nan)

imputer = SimpleImputer(strategy='median')
df[zero_as_nan_cols] = imputer.fit_transform(df[zero_as_nan_cols])

st.success("Preprocessing complete")

# -------------------------
# Model Training
# -------------------------
st.header("Model Training & Evaluation")

model_choice = st.selectbox("Choose Model", ["Logistic Regression", "Random Forest"])

X = df.drop(columns=['Outcome'])
y = df['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

if model_choice == "Logistic Regression":
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', LogisticRegression(max_iter=1000, solver='liblinear'))
    ])
    param_grid = {'clf__C':[0.01,0.1,1,10]}
else:
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('clf', RandomForestClassifier(random_state=42))
    ])
    param_grid = {'clf__n_estimators':[50,100], 'clf__max_depth':[None,5,10]}

if st.button("Train Model"):
    with st.spinner("Training model..."):
        gs = GridSearchCV(pipe, param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
        gs.fit(X_train, y_train)
        model = gs.best_estimator_
        st.session_state['model'] = model

    # Evaluation
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1]

    st.subheader("Evaluation Metrics")
    st.write("Accuracy:", accuracy_score(y_test, y_pred))
    st.write("Precision:", precision_score(y_test, y_pred))
    st.write("Recall:", recall_score(y_test, y_pred))
    st.write("F1 Score:", f1_score(y_test, y_pred))
    st.write("ROC AUC:", roc_auc_score(y_test, y_proba))

    # Confusion matrix
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=ax)
    st.pyplot(fig)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test,y_proba):.3f}")
    ax.plot([0,1],[0,1],'--')
    ax.legend()
    st.pyplot(fig)

# -------------------------
# Interactive Prediction
# -------------------------
st.header("Interactive Prediction")
if 'model' in st.session_state:
    model = st.session_state['model']
    st.write("Enter patient values for prediction:")

    inputs = {}
    for col in X.columns:
        val = st.number_input(col, value=float(df[col].median()))
        inputs[col] = val

    if st.button("Predict"):
        x_input = np.array([list(inputs.values())])
        pred = model.predict(x_input)[0]
        proba = model.predict_proba(x_input)[0,1]
        st.metric("Prediction (0=no diabetes, 1=diabetes)", int(pred))
        st.progress(float(proba))
        st.write(f"Probability of diabetes: {proba:.3f}")
