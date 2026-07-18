"""
===========================================================
Advanced Credit Card Fraud Detection
CodSoft Internship Project
Dataset:
https://www.kaggle.com/datasets/kartik2112/fraud-detection
===========================================================
"""

# ==========================================================
# IMPORT LIBRARIES
# ==========================================================

import os
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import train_test_split

# ==========================================================
# CREATE FOLDERS
# ==========================================================

os.makedirs("graphs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ==========================================================
# LOAD DATASET
# ==========================================================

print("="*60)
print("Loading Dataset...")
print("="*60)

train = pd.read_csv("fraudTrain.csv")
test = pd.read_csv("fraudTest.csv")

print("\nTrain Shape :", train.shape)
print("Test Shape  :", test.shape)

# ==========================================================
# BASIC INFORMATION
# ==========================================================

print("\nDataset Information\n")

print(train.info())

print("\nMissing Values\n")

print(train.isnull().sum())

print("\nDuplicate Rows :", train.duplicated().sum())

train.drop_duplicates(inplace=True)

# ==========================================================
# FRAUD DISTRIBUTION
# ==========================================================

print("\nFraud Distribution\n")

print(train["is_fraud"].value_counts())

plt.figure(figsize=(6,4))

train["is_fraud"].value_counts().plot(kind="bar")

plt.title("Fraud vs Genuine")

plt.xlabel("Class")

plt.ylabel("Transactions")

plt.tight_layout()

plt.savefig("graphs/class_distribution.png")

plt.close()

# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

print("\nCreating New Features...")

for df in [train, test]:

    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"]
    )

    df["hour"] = df["trans_date_trans_time"].dt.hour

    df["day"] = df["trans_date_trans_time"].dt.day

    df["month"] = df["trans_date_trans_time"].dt.month

    df["weekday"] = df["trans_date_trans_time"].dt.weekday

    df["weekend"] = (
        df["weekday"] >= 5
    ).astype(int)

    df["customer_age"] = (
        2020 -
        pd.to_datetime(df["dob"]).dt.year
    )

    df["distance"] = np.sqrt(

        (df["lat"] - df["merch_lat"])**2 +

        (df["long"] - df["merch_long"])**2

    )

print("Feature Engineering Completed!")

# ==========================================================
# REMOVE UNUSED COLUMNS
# ==========================================================

drop_columns = [

    "Unnamed: 0",

    "trans_num",

    "first",

    "last",

    "street",

    "city",

    "state",

    "zip",

    "dob",

    "trans_date_trans_time"

]

for col in drop_columns:

    if col in train.columns:

        train.drop(col, axis=1, inplace=True)

    if col in test.columns:

        test.drop(col, axis=1, inplace=True)

print("\nColumns After Dropping\n")

print(train.columns)

# ==========================================================
# ENCODE CATEGORICAL FEATURES
# ==========================================================

print("\nEncoding Categorical Columns...")

categorical_columns = train.select_dtypes(
    include="object"
).columns

encoder = OrdinalEncoder(

    handle_unknown="use_encoded_value",

    unknown_value=-1

)

train[categorical_columns] = encoder.fit_transform(

    train[categorical_columns]

)

test[categorical_columns] = encoder.transform(

    test[categorical_columns]

)

joblib.dump(

    encoder,

    "models/encoder.pkl"

)

print("Encoding Completed!")

# ==========================================================
# SPLIT FEATURES
# ==========================================================

X_train = train.drop(

    "is_fraud",

    axis=1

)

Y_train = train["is_fraud"]

X_test = test.drop(

    "is_fraud",

    axis=1

)

Y_test = test["is_fraud"]
X_train = train.drop("is_fraud", axis=1)
Y_train = train["is_fraud"]

X_test = test.drop("is_fraud", axis=1)
Y_test = test["is_fraud"]

# Save feature column names
X_train_columns = X_train.columns.tolist()

joblib.dump(
    X_train_columns,
    "models/feature_columns.pkl"
)

print("\nScaling Features...")

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("\nTraining Shape :", X_train.shape)

print("Testing Shape  :", X_test.shape)

# ==========================================================
# FEATURE SCALING
# ==========================================================

print("\nScaling Features...")

scaler = StandardScaler()

X_train = scaler.fit_transform(

    X_train

)

X_test = scaler.transform(

    X_test

)

joblib.dump(

    scaler,

    "models/scaler.pkl"

)

print("Scaling Completed!")

print("\nPart 1 Completed Successfully!")
# ==========================================================
# PART 2 : MODEL TRAINING
# ==========================================================

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
# ==========================================================
# CREATE MODELS
# ==========================================================

models = {

    "Logistic Regression": LogisticRegression(

        max_iter=1000,

        class_weight="balanced",

        random_state=42

    ),

    "Decision Tree": DecisionTreeClassifier(

        max_depth=15,

        random_state=42

    ),

    "Random Forest": RandomForestClassifier(

        n_estimators=50,

        max_depth=12,

        class_weight="balanced",

        random_state=42,

        n_jobs=-1

    ),

    "Extra Trees": ExtraTreesClassifier(

        n_estimators=50,

        class_weight="balanced",

        random_state=42,

        n_jobs=-1

    )

}

# ==========================================================
# TRAIN MODELS
# ==========================================================

results = []

best_auc = 0

best_model = None

best_model_name = ""

for name, model in models.items():

    print("\n" + "=" * 60)

    print("Training :", name)

    print("=" * 60)

    model.fit(X_train, Y_train)

    prediction = model.predict(X_test)

    probability = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(

        Y_test,

        prediction

    )

    precision = precision_score(

        Y_test,

        prediction

    )

    recall = recall_score(

        Y_test,

        prediction

    )

    f1 = f1_score(

        Y_test,

        prediction

    )

    auc = roc_auc_score(

        Y_test,

        probability

    )

    print("\nAccuracy :", accuracy)

    print("Precision :", precision)

    print("Recall :", recall)

    print("F1 Score :", f1)

    print("ROC AUC :", auc)

    print("\nClassification Report\n")

    print(

        classification_report(

            Y_test,

            prediction

        )

    )

    cm = confusion_matrix(

        Y_test,

        prediction

    )

    print("\nConfusion Matrix\n")

    print(cm)

    results.append([

        name,

        accuracy,

        precision,

        recall,

        f1,

        auc

    ])

    if auc > best_auc:

        best_auc = auc

        best_model = model

        best_model_name = name

# ==========================================================
# MODEL COMPARISON
# ==========================================================

results = pd.DataFrame(

    results,

    columns=[

        "Model",

        "Accuracy",

        "Precision",

        "Recall",

        "F1",

        "ROC_AUC"

    ]

)

print("\n")

print("="*60)

print("MODEL COMPARISON")

print("="*60)

print(results)

# ==========================================================
# SAVE BEST MODEL
# ==========================================================

joblib.dump(

    best_model,

    "models/best_model.pkl"

)

print("\nBest Model :", best_model_name)

print("ROC AUC :", best_auc)

print("\nModel Saved Successfully!")

print("\nPart 2 Completed Successfully!")
# ==========================================================
# PART 3 : VISUALIZATION
# ==========================================================

import seaborn as sns

os.makedirs("graphs", exist_ok=True)

# ----------------------------------------------------------
# MODEL COMPARISON BAR CHART
# ----------------------------------------------------------

plt.figure(figsize=(10,6))

sns.barplot(
    data=results,
    x="Model",
    y="ROC_AUC"
)

plt.title("Model Comparison (ROC AUC)")

plt.xticks(rotation=20)

plt.tight_layout()

plt.savefig("graphs/model_comparison.png")

plt.close()

# ----------------------------------------------------------
# CONFUSION MATRIX
# ----------------------------------------------------------

from sklearn.metrics import ConfusionMatrixDisplay

prediction = best_model.predict(X_test)

cm = confusion_matrix(Y_test, prediction)

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=["Genuine","Fraud"]

)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.tight_layout()

plt.savefig("graphs/confusion_matrix.png")

plt.close()

# ----------------------------------------------------------
# ROC CURVE
# ----------------------------------------------------------

probability = best_model.predict_proba(X_test)[:,1]

fpr, tpr, threshold = roc_curve(

    Y_test,

    probability

)

plt.figure(figsize=(7,6))

plt.plot(

    fpr,

    tpr,

    linewidth=2,

    label="ROC Curve"

)

plt.plot(

    [0,1],

    [0,1],

    linestyle="--",

    color="red"

)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve")

plt.legend()

plt.tight_layout()

plt.savefig("graphs/roc_curve.png")

plt.close()

# ----------------------------------------------------------
# PRECISION RECALL CURVE
# ----------------------------------------------------------

from sklearn.metrics import precision_recall_curve

precision, recall, _ = precision_recall_curve(

    Y_test,

    probability

)

plt.figure(figsize=(7,6))

plt.plot(

    recall,

    precision,

    linewidth=2

)

plt.xlabel("Recall")

plt.ylabel("Precision")

plt.title("Precision Recall Curve")

plt.tight_layout()

plt.savefig("graphs/precision_recall_curve.png")

plt.close()

# ----------------------------------------------------------
# FEATURE IMPORTANCE
# ----------------------------------------------------------

if hasattr(best_model, "feature_importances_"):

    importance = pd.DataFrame({

        "Feature": train.drop(

            "is_fraud",

            axis=1

        ).columns,

        "Importance": best_model.feature_importances_

    })

    importance = importance.sort_values(

        by="Importance",

        ascending=False

    )

    plt.figure(figsize=(12,8))

    sns.barplot(

        data=importance.head(20),

        x="Importance",

        y="Feature"

    )

    plt.title("Top 20 Important Features")

    plt.tight_layout()

    plt.savefig("graphs/feature_importance.png")

    plt.close()

# ----------------------------------------------------------
# SAVE METRICS
# ----------------------------------------------------------

results.to_csv(

    "graphs/model_results.csv",

    index=False

)

print("\nGraphs Saved Successfully!")

print("Location : graphs/")

print("""

Generated Files

✓ model_comparison.png

✓ confusion_matrix.png

✓ roc_curve.png

✓ precision_recall_curve.png

✓ feature_importance.png

✓ model_results.csv

""")

print("\nPart 3 Completed Successfully!")
# ==========================================================
# PREDICT.PY
# ==========================================================

import joblib
import pandas as pd
import numpy as np

# ----------------------------------------------------------
# LOAD SAVED FILES
# ----------------------------------------------------------

model = joblib.load("models/best_model.pkl")
encoder = joblib.load("models/encoder.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

print("Model Loaded Successfully")

# ----------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------

data = pd.read_csv("fraudTest.csv")

# ----------------------------------------------------------
# FEATURE ENGINEERING
# ----------------------------------------------------------

data["trans_date_trans_time"] = pd.to_datetime(
    data["trans_date_trans_time"]
)

data["hour"] = data["trans_date_trans_time"].dt.hour
data["day"] = data["trans_date_trans_time"].dt.day
data["month"] = data["trans_date_trans_time"].dt.month
data["weekday"] = data["trans_date_trans_time"].dt.weekday

data["weekend"] = (
    data["weekday"] >= 5
).astype(int)

data["customer_age"] = (
    2020 -
    pd.to_datetime(data["dob"]).dt.year
)

data["distance"] = np.sqrt(

    (data["lat"] - data["merch_lat"])**2 +

    (data["long"] - data["merch_long"])**2

)

# ----------------------------------------------------------
# REMOVE UNUSED COLUMNS
# ----------------------------------------------------------

drop_columns = [

    "Unnamed: 0",

    "trans_num",

    "first",

    "last",

    "street",

    "city",

    "state",

    "zip",

    "dob",

    "trans_date_trans_time"

]

for col in drop_columns:

    if col in data.columns:

        data.drop(col, axis=1, inplace=True)

# ----------------------------------------------------------
# ENCODE
# ----------------------------------------------------------

categorical_columns = data.select_dtypes(
    include="object"
).columns

data[categorical_columns] = encoder.transform(
    data[categorical_columns]
)

# ----------------------------------------------------------
# REMOVE TARGET
# ----------------------------------------------------------

if "is_fraud" in data.columns:

    actual = data["is_fraud"]

    data = data.drop("is_fraud", axis=1)

# ----------------------------------------------------------
# REORDER COLUMNS
# ----------------------------------------------------------

data = data[feature_columns]

# ----------------------------------------------------------
# SCALE
# ----------------------------------------------------------

data = scaler.transform(data)

# ----------------------------------------------------------
# PREDICT
# ----------------------------------------------------------

prediction = model.predict(data)

probability = model.predict_proba(data)[:,1]

result = pd.DataFrame({

    "Prediction":prediction,

    "Fraud Probability":probability

})

print(result.head())

result.to_csv(

    "prediction_results.csv",

    index=False

)

print("\nPrediction Saved Successfully")
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -------------------------------
# PAGE SETTINGS
# -------------------------------

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Fraud Detection System")
st.write("Detect whether a transaction is Fraud or Genuine.")

# -------------------------------
# LOAD MODEL
# -------------------------------

model = joblib.load("models/best_model.pkl")
encoder = joblib.load("models/encoder.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")

# -------------------------------
# FILE UPLOAD
# -------------------------------

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")

    st.dataframe(df.head())

    # -------------------------------
    # FEATURE ENGINEERING
    # -------------------------------

    df["trans_date_trans_time"] = pd.to_datetime(
        df["trans_date_trans_time"]
    )

    df["hour"] = df["trans_date_trans_time"].dt.hour

    df["day"] = df["trans_date_trans_time"].dt.day

    df["month"] = df["trans_date_trans_time"].dt.month

    df["weekday"] = df["trans_date_trans_time"].dt.weekday

    df["weekend"] = (df["weekday"] >= 5).astype(int)

    df["customer_age"] = (
        2020 -
        pd.to_datetime(df["dob"]).dt.year
    )

    df["distance"] = np.sqrt(

        (df["lat"]-df["merch_lat"])**2 +

        (df["long"]-df["merch_long"])**2

    )

    # -------------------------------
    # DROP COLUMNS
    # -------------------------------

    drop_columns = [

        "Unnamed: 0",

        "trans_num",

        "first",

        "last",

        "street",

        "city",

        "state",

        "zip",

        "dob",

        "trans_date_trans_time"

    ]

    for col in drop_columns:

        if col in df.columns:

            df.drop(col,axis=1,inplace=True)

    # -------------------------------
    # ENCODE
    # -------------------------------

    categorical = df.select_dtypes(include="object").columns

    df[categorical] = encoder.transform(df[categorical])

    if "is_fraud" in df.columns:

        df = df.drop("is_fraud",axis=1)

    # -------------------------------
    # REORDER
    # -------------------------------

    df = df[feature_columns]

    # -------------------------------
    # SCALE
    # -------------------------------

    df = scaler.transform(df)

    # -------------------------------
    # PREDICT
    # -------------------------------

    prediction = model.predict(df)

    probability = model.predict_proba(df)[:,1]

    result = pd.DataFrame({

        "Prediction":prediction,

        "Fraud Probability":probability

    })

    result["Prediction"] = result["Prediction"].map({

        0:"Genuine",

        1:"Fraud"

    })

    st.subheader("Prediction Result")

    st.dataframe(result)

    st.download_button(

        "Download Result",

        result.to_csv(index=False),

        "prediction.csv",

        "text/csv"

    )
    