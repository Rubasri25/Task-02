import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(r"C:\Users\acer\Downloads\archive (2)\Housing.csv")

print("========== DATASET INFORMATION ==========")
print("Dataset Shape:", df.shape)
print(df.head())

# Remove duplicates and missing target values
df = df.drop_duplicates()
df = df.dropna(subset=["price"])
# ==========================================
# 2. CREATE PRICE CATEGORIES
# ==========================================

# Median price is the classification cutoff
price_cutoff = df["price"].median()

# 0 = Low-priced house
# 1 = High-priced house

df["Price_Category"] = (
    df["price"] > price_cutoff
).astype(int)

print("\nPrice Cutoff:", price_cutoff)
print("0 = Low-priced House")
print("1 = High-priced House")

print("\nCategory Distribution:")
print(df["Price_Category"].value_counts())

# ==========================================
# 3. PREPARE INPUT AND OUTPUT
# ==========================================

# Remove original price to avoid data leakage
X = df.drop(["price", "Price_Category"], axis=1)
y = df["Price_Category"]

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=np.number
).columns.tolist()

# Numerical preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])
# ==========================================
# 4. TRAIN AND TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ==========================================
# 5. CREATE CLASSIFICATION MODELS
# ==========================================

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Change threshold to test different values
THRESHOLD = 0.50

results = []
roc_data = {}
# ==========================================
# 6. TRAIN AND TEST MODELS
# ==========================================

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predict probabilities
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Apply threshold
    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # ======================================
    # 7. CALCULATE EVALUATION METRICS
    # ======================================

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    # Confusion Matrix
    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    # True Positive Rate
    tpr = tp / (tp + fn) if (tp + fn) else 0

    # False Positive Rate
    fpr = fp / (fp + tn) if (fp + tn) else 0

    # AUC Score
    auc_score = roc_auc_score(y_test, probabilities)

    # ROC Curve
    fpr_curve, tpr_curve, thresholds = roc_curve(
        y_test, probabilities
    )

    roc_data[name] = (
        fpr_curve, tpr_curve, auc_score
    )

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "TPR": tpr,
        "FPR": fpr,
        "AUC": auc_score
    })

    # ======================================
    # 8. DISPLAY RESULTS
    # ======================================

    print("\n===================================")
    print("MODEL:", name)
    print("===================================")

    print("Threshold:", THRESHOLD)
    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("True Positive Rate:", round(tpr, 4))
    print("False Positive Rate:", round(fpr, 4))
    print("AUC Score:", round(auc_score, 4))

    print("\nConfusion Matrix:")
    print(cm)
# ======================================
    # 9. CONFUSION MATRIX GRAPH
    # ======================================

    plt.figure(figsize=(6, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low Price", "High Price"],
        yticklabels=["Low Price", "High Price"]
    )

    plt.title(name + " - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    plt.savefig(
        name.replace(" ", "_") + "_confusion.png"
    )
    plt.savefig("confusion_matrix.png")
plt.close()


# ==========================================
# 10. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

print("\n========== MODEL PERFORMANCE ==========")
print(results_df.to_string(index=False))

# ==========================================
# 11. ACCURACY COMPARISON GRAPH
# ==========================================

plt.figure(figsize=(8, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="Accuracy"
)

plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)

plt.tight_layout()
plt.savefig("accuracy_comparison.png")
plt.close()

# ==========================================
# 12. ROC CURVE
# ==========================================

plt.figure(figsize=(8, 6))

for name, (fpr_curve, tpr_curve, auc_score) in roc_data.items():

    plt.plot(
        fpr_curve,
        tpr_curve,
        label=f"{name} (AUC={auc_score:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    "k--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")

plt.legend()
plt.grid()

plt.tight_layout()
plt.savefig("roc_curve.png")
plt.close()

# ==========================================
# 13. TPR AND FPR COMPARISON
# ==========================================

plt.figure(figsize=(8, 5))

plt.plot(
    results_df["Model"],
    results_df["TPR"],
    marker="o",
    label="TPR"
)

plt.plot(
    results_df["Model"],
    results_df["FPR"],
    marker="s",
    label="FPR"
)

plt.title("TPR and FPR Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Rate")

plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig("tpr_fpr_comparison.png")
plt.close()
# ==========================================
# 14. THRESHOLD COMPARISON
# ==========================================

threshold_values = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

threshold_results = []

for threshold in threshold_values:

    for name, (fpr_curve, tpr_curve, auc_score) in roc_data.items():

        # Reuse the corresponding model probabilities
        # Probabilities are stored below in a separate
        # evaluation pass for threshold comparison.

        pass

# Recalculate probabilities for threshold comparison
for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    for threshold in threshold_values:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        acc = accuracy_score(y_test, predictions)

        cm = confusion_matrix(
            y_test, predictions, labels=[0, 1]
        )

        tn, fp, fn, tp = cm.ravel()

        tpr = tp / (tp + fn) if (tp + fn) else 0
        fpr = fp / (fp + tn) if (fp + tn) else 0

        threshold_results.append({
            "Model": name,
            "Threshold": threshold,
            "Accuracy": acc,
            "TPR": tpr,
            "FPR": fpr
        })

threshold_df = pd.DataFrame(threshold_results)

print("\n========== THRESHOLD COMPARISON ==========")
print(threshold_df.to_string(index=False))

# Threshold graph for Logistic Regression
lr_results = threshold_df[
    threshold_df["Model"] == "Logistic Regression"
]

plt.figure(figsize=(8, 5))

plt.plot(
    lr_results["Threshold"],
    lr_results["Accuracy"],
    marker="o",
    label="Accuracy"
)

plt.plot(
    lr_results["Threshold"],
    lr_results["TPR"],
    marker="s",
    label="TPR"
)

plt.plot(
    lr_results["Threshold"],
    lr_results["FPR"],
    marker="^",
    label="FPR"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Threshold vs Performance - Logistic Regression")

plt.legend()
plt.grid()
plt.tight_layout()

plt.savefig("threshold_comparison.png")
plt.close()

# ==========================================
# 15. BEST MODEL
# ==========================================

best_model = results_df.loc[
    results_df["Accuracy"].idxmax()
]

print("\n========== BEST MODEL ==========")
print("Model:", best_model["Model"])
print("Accuracy:", round(best_model["Accuracy"] * 100, 2), "%")
print("AUC:", round(best_model["AUC"], 4))

print("\nPROJECT COMPLETED SUCCESSFULLY!")




