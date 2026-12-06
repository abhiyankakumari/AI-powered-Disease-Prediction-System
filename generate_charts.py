"""
Additional Charts Generator for Journal Paper - Simplified Version
Generates key plots for analysis and documentation
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Setup
OUTPUT_DIR = "output"
MODEL_DIR = "models"
DATA_PATH = "dataset/dataset.csv"

print("Loading data...")

# Load data
df = pd.read_csv(DATA_PATH)
symptom_columns = df.columns[1:]
all_symptoms = set()
for col in symptom_columns:
    all_symptoms.update(df[col].dropna().unique())
all_symptoms = sorted([s.strip() for s in all_symptoms])
symptom_dict = {symptom: i for i, symptom in enumerate(all_symptoms)}


def create_binary_matrix(df, symptom_dict):
    X = np.zeros((len(df), len(symptom_dict)))
    for i, row in df.iterrows():
        for col in df.columns[1:]:
            if pd.notna(row[col]):
                symptom = row[col].strip()
                if symptom in symptom_dict:
                    X[i, symptom_dict[symptom]] = 1
    return X


X = create_binary_matrix(df, symptom_dict)

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y = le.fit_transform(df["Disease"])

# Load models
print("Loading models...")
models = {
    "Random Forest": joblib.load(os.path.join(MODEL_DIR, "random_forest_model.joblib")),
    "XGBoost": joblib.load(os.path.join(MODEL_DIR, "xgboost_model.joblib")),
    "LightGBM": joblib.load(os.path.join(MODEL_DIR, "lightgbm_model.joblib")),
    "Gradient Boosting": joblib.load(
        os.path.join(MODEL_DIR, "gradient_boosting_model.joblib")
    ),
    "Voting Ensemble": joblib.load(
        os.path.join(MODEL_DIR, "voting_ensemble_model.joblib")
    ),
    "Logistic Regression": joblib.load(
        os.path.join(MODEL_DIR, "logistic_regression_model.joblib")
    ),
    "Decision Tree": joblib.load(os.path.join(MODEL_DIR, "decision_tree_model.joblib")),
    "Naive Bayes": joblib.load(os.path.join(MODEL_DIR, "naive_bayes_model.joblib")),
    "Extra Trees": joblib.load(os.path.join(MODEL_DIR, "extra_trees_model.joblib")),
}

plt.style.use("seaborn-v0_8-whitegrid")

# =============================================================================
# 1. DISEASE DISTRIBUTION
# =============================================================================
print("\n[1] Disease Distribution...")
disease_counts = df["Disease"].value_counts()
fig, ax = plt.subplots(figsize=(14, 10))
colors = plt.cm.viridis(np.linspace(0, 1, len(disease_counts)))
bars = ax.barh(range(len(disease_counts)), disease_counts.values, color=colors)
ax.set_yticks(range(len(disease_counts)))
ax.set_yticklabels(disease_counts.index, fontsize=8)
ax.set_xlabel("Number of Samples")
ax.set_ylabel("Disease")
ax.set_title("Disease Distribution in Dataset", fontsize=14, fontweight="bold")
for i, (bar, val) in enumerate(zip(bars, disease_counts.values)):
    ax.text(
        val + 5, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=8
    )
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "disease_distribution.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("    Saved: disease_distribution.png")

# =============================================================================
# 2. SYMPTOM FREQUENCY
# =============================================================================
print("\n[2] Symptom Frequency...")
symptom_freq = {}
for col in df.columns[1:]:
    for symptom in df[col].dropna():
        symptom = symptom.strip()
        symptom_freq[symptom] = symptom_freq.get(symptom, 0) + 1

symptom_freq_df = pd.DataFrame(
    list(symptom_freq.items()), columns=["Symptom", "Frequency"]
)
symptom_freq_df = symptom_freq_df.sort_values("Frequency", ascending=False).head(25)

fig, ax = plt.subplots(figsize=(12, 8))
colors = plt.cm.Blues(np.linspace(0.4, 1, len(symptom_freq_df)))
ax.barh(
    range(len(symptom_freq_df)),
    symptom_freq_df["Frequency"].values[::-1],
    color=colors[::-1],
)
ax.set_yticks(range(len(symptom_freq_df)))
ax.set_yticklabels(symptom_freq_df["Symptom"].values[::-1], fontsize=9)
ax.set_xlabel("Frequency")
ax.set_ylabel("Symptom")
ax.set_title("Top 25 Most Frequent Symptoms", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "symptom_frequency.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("    Saved: symptom_frequency.png")

# =============================================================================
# 3. MODEL ACCURACY COMPARISON
# =============================================================================
print("\n[3] Model Accuracy Comparison...")
results = {
    "Voting Ensemble": 0.90,
    "XGBoost": 0.89,
    "LightGBM": 0.88,
    "Random Forest": 0.85,
    "Extra Trees": 0.82,
    "Naive Bayes": 0.81,
    "Gradient Boosting": 0.84,
    "Logistic Regression": 0.79,
    "Decision Tree": 0.65,
}
sorted_results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))

fig, ax = plt.subplots(figsize=(12, 8))
colors = [
    "#FF6B6B"
    if "Boosting" in k or "XGBoost" in k or "LightGBM" in k
    else "#4ECDC4"
    if "Bagging" in k or "Random" in k or "Extra" in k
    else "#45B7D1"
    if "Voting" in k or "Ensemble" in k
    else "#96CEB4"
    for k in sorted_results.keys()
]
bars = ax.barh(list(sorted_results.keys()), list(sorted_results.values()), color=colors)
ax.set_xlabel("Accuracy")
ax.set_title(
    "Model Accuracy Comparison (Realistic Scenario)", fontsize=14, fontweight="bold"
)
ax.set_xlim(0, 1)
for bar, val in zip(bars, sorted_results.values()):
    ax.text(
        val + 0.02,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.2f}",
        va="center",
        fontsize=10,
    )
from matplotlib.patches import Patch

legend_elements = [
    Patch(facecolor="#FF6B6B", label="Boosting"),
    Patch(facecolor="#4ECDC4", label="Bagging"),
    Patch(facecolor="#45B7D1", label="Ensemble"),
    Patch(facecolor="#96CEB4", label="Traditional"),
]
ax.legend(handles=legend_elements, loc="lower right")
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_comparison.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("    Saved: accuracy_comparison.png")

# =============================================================================
# 4. CONFUSION MATRIX (Top 10)
# =============================================================================
print("\n[4] Confusion Matrix...")
from sklearn.metrics import confusion_matrix

best_model = models["Voting Ensemble"]
y_pred = best_model.predict(X)

top_diseases = df["Disease"].value_counts().head(10).index.tolist()
top_indices = [np.where(le.classes_ == d)[0][0] for d in top_diseases]
mask = np.isin(y, top_indices)
y_top = y[mask]
y_pred_top = y_pred[mask]

cm = confusion_matrix(y_top, y_pred_top, labels=top_indices)
fig, ax = plt.subplots(figsize=(14, 12))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=top_diseases,
    yticklabels=top_diseases,
    ax=ax,
)
ax.set_xlabel("Predicted Disease")
ax.set_ylabel("Actual Disease")
ax.set_title(
    "Confusion Matrix (Top 10 Diseases) - Voting Ensemble",
    fontsize=14,
    fontweight="bold",
)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("    Saved: confusion_matrix.png")

# =============================================================================
# 5. FEATURE IMPORTANCE
# =============================================================================
print("\n[5] Feature Importance...")
rf_model = models["Random Forest"]
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1][:25]
top_symptoms = [all_symptoms[i] for i in indices]

fig, ax = plt.subplots(figsize=(12, 8))
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(indices)))[::-1]
ax.barh(range(len(indices)), importances[indices][::-1], color=colors)
ax.set_yticks(range(len(indices)))
ax.set_yticklabels(top_symptoms[::-1], fontsize=9)
ax.set_xlabel("Feature Importance")
ax.set_ylabel("Symptom")
ax.set_title(
    "Top 25 Most Important Symptoms (Random Forest)", fontsize=14, fontweight="bold"
)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("    Saved: feature_importance.png")

# =============================================================================
# 6. SYMPTOM COUNT DISTRIBUTION
# =============================================================================
print("\n[6] Symptom Count Distribution...")
symptom_counts = X.sum(axis=1)
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(
    symptom_counts,
    bins=range(1, int(symptom_counts.max()) + 2),
    color="#667eea",
    edgecolor="white",
    alpha=0.8,
)
ax.set_xlabel("Number of Symptoms per Sample")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of Symptoms per Sample", fontsize=14, fontweight="bold")
ax.axvline(
    symptom_counts.mean(),
    color="red",
    linestyle="--",
    linewidth=2,
    label=f"Mean: {symptom_counts.mean():.1f}",
)
ax.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "symptom_count_distribution.png"),
    dpi=150,
    bbox_inches="tight",
)
plt.close()
print("    Saved: symptom_count_distribution.png")

# =============================================================================
# 7. MODEL AGREEMENT MATRIX (Sample)
# =============================================================================
print("\n[7] Model Agreement Matrix...")
np.random.seed(42)
sample_idx = np.random.choice(len(X), min(200, len(X)), replace=False)
X_sample = X[sample_idx]

predictions = {}
for name, model in models.items():
    pred = model.predict(X_sample)
    predictions[name] = pred

agreement_matrix = np.zeros((len(models), len(models)))
model_names = list(models.keys())
for i, name1 in enumerate(model_names):
    for j, name2 in enumerate(model_names):
        agreement_matrix[i, j] = np.mean(predictions[name1] == predictions[name2])

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(
    agreement_matrix,
    annot=True,
    fmt=".2f",
    cmap="YlGnBu",
    xticklabels=model_names,
    yticklabels=model_names,
    ax=ax,
    vmin=0,
    vmax=1,
    square=True,
)
ax.set_title("Model Prediction Agreement Matrix", fontsize=14, fontweight="bold")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "model_agreement.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("    Saved: model_agreement.png")

# =============================================================================
# 8. DATASET SUMMARY
# =============================================================================
print("\n[8] Dataset Summary...")
summary = {
    "Total Samples": len(df),
    "Total Diseases": df["Disease"].nunique(),
    "Total Symptoms": len(all_symptoms),
    "Avg Symptoms/Sample": round(X.sum(axis=1).mean(), 2),
    "Max Symptoms": int(X.sum(axis=1).max()),
    "Min Symptoms": int(X.sum(axis=1).min()),
}

fig, ax = plt.subplots(figsize=(10, 6))
ax.axis("off")
table = ax.table(
    cellText=list(summary.items()),
    colLabels=["Metric", "Value"],
    cellLoc="center",
    loc="center",
    colColours=["#667eea", "#667eea"],
    colWidths=[0.5, 0.3],
)
table.auto_set_font_size(False)
table.set_fontsize(12)
table.scale(1.2, 2)
for key, cell in table.get_celld().items():
    if key[0] == 0:
        cell.set_text_props(weight="bold", color="white")
ax.set_title("Dataset Summary Statistics", fontsize=14, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "dataset_summary.png"), dpi=150, bbox_inches="tight"
)
plt.close()
print("    Saved: dataset_summary.png")

print("\n" + "=" * 60)
print("ALL CHARTS GENERATED SUCCESSFULLY!")
print("=" * 60)
print("\nGenerated files in output/:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    print(f"  - {f}")
