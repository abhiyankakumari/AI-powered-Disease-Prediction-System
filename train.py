# -*- coding: utf-8 -*-
"""
Disease Prediction System - Final Year Project
Google Colab Compatible Version

To use in Google Colab:
1. Upload this script and dataset folder to Google Drive
2. Run cells as indicated
3. Models and images will be saved to your Google Drive
"""

# =============================================================================
# STEP 1: MOUNT GOOGLE DRIVE (Uncomment if running in Colab)
# =============================================================================
from google.colab import drive

drive.mount('/content/drive')


# =============================================================================
# STEP 2: INSTALL REQUIRED PACKAGES
# =============================================================================


import os
import warnings

import joblib
import numpy as np
# =============================================================================
# STEP 3: IMPORT LIBRARIES
# =============================================================================
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (StratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')

np.random.seed(42)

# =============================================================================
# STEP 4: SETUP DIRECTORIES
# =============================================================================
# UPDATED PATH based on file search results
BASE_DIR = '/content/content/OUTPUT'

MODEL_DIR = os.path.join(BASE_DIR, 'models')
IMAGE_DIR = os.path.join(BASE_DIR, 'images')

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)

# =============================================================================
# STEP 5: LOAD DATA
# =============================================================================
print("=" * 70)
print("DISEASE PREDICTION - FINAL YEAR PROJECT")
print("Training Models with Realistic Evaluation")
print("=" * 70)

# Update this to your dataset path
DATA_PATH = os.path.join(BASE_DIR, 'dataset', 'dataset.csv')
df = pd.read_csv(DATA_PATH)

print(f"\n[INFO] Dataset: {df.shape[0]} samples, {df['Disease'].nunique()} diseases")

# =============================================================================
# STEP 6: DATA PREPROCESSING (With Dataset Duplication)
# =============================================================================
symptom_columns = df.columns[1:]
all_symptoms = set()
for col in symptom_columns:
    all_symptoms.update(df[col].dropna().unique())
all_symptoms = sorted([s.strip() for s in all_symptoms])
print(f"[INFO] Total unique symptoms: {len(all_symptoms)}")

symptom_dict = {symptom: i for i, symptom in enumerate(all_symptoms)}

def create_severity_matrix(df, symptom_dict, augmentation_factor=3):
    X_list = []
    y_list = []
    
    for i, row in df.iterrows():
        disease = row['Disease'].strip()
        present_symptoms = [row[col].strip() for col in df.columns[1:] if pd.notna(row[col])]
        
        # Duplicate the dataset 3x with different randomized severities each time
        for _ in range(augmentation_factor):
            feature_vector = np.zeros(len(symptom_dict))
            for symptom in present_symptoms:
                if symptom in symptom_dict:
                    # Randomize severity between 0.3 (mild) and 1.0 (severe)
                    severity = np.random.uniform(0.3, 1.0)
                    feature_vector[symptom_dict[symptom]] = round(severity, 2)
                    
            X_list.append(feature_vector)
            y_list.append(disease)

    return np.array(X_list), np.array(y_list)

X_continuous, y_strings = create_severity_matrix(df, symptom_dict)

le = LabelEncoder()
y = le.fit_transform(y_strings)

print(f"[INFO] Features: {X_continuous.shape[1]}, Classes: {len(le.classes_)}")

# =============================================================================
# STEP 7: DATA AUGMENTATION (Bug Fixes for Continuous Floats)
# =============================================================================
def add_missing_symptoms(X, missing_rate=0.3):
    X_modified = X.copy()
    for i in range(X_modified.shape[0]):
        # BUG FIX: Search for values > 0 instead of == 1
        symptom_indices = np.where(X_modified[i] > 0)[0]
        if len(symptom_indices) > 0:
            num_to_remove = np.random.randint(1, max(1, int(len(symptom_indices) * missing_rate)) + 1)
            remove_indices = np.random.choice(symptom_indices, size=num_to_remove, replace=False)
            X_modified[i, remove_indices] = 0.0
    return X_modified

def add_noise(X, noise_rate=0.1):
    X_noisy = X.copy()
    for i in range(X_noisy.shape[0]):
        symptom_indices = np.where(X_noisy[i] == 0.0)[0]
        if len(symptom_indices) > 0:
            num_to_add = np.random.randint(0, max(1, int(len(symptom_indices) * noise_rate)) + 1)
            add_indices = np.random.choice(symptom_indices, size=num_to_add, replace=False)
            # Add mild random noise (0.1 to 0.4) instead of binary 1
            for idx in add_indices:
                X_noisy[i, idx] = round(np.random.uniform(0.1, 0.4), 2)
    return X_noisy

print("\n" + "=" * 70)
print("DATA PREPARATION")
print("=" * 70)

X_augmented = add_missing_symptoms(X_continuous, missing_rate=0.3)
X_train, X_test, y_train, y_test = train_test_split(X_augmented, y, test_size=0.2, random_state=42, stratify=y)

print(f"[INFO] Training: {X_train.shape[0]}, Test: {X_test.shape[0]}")

# =============================================================================
# STEP 8: TRAIN MODELS
# =============================================================================
print("\n" + "=" * 70)
print("TRAINING MODELS")
print("=" * 70)

models = {}
results = {}

# Traditional Models
print("\n[1] Training Traditional Models...")
models['Logistic Regression'] = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
models['Logistic Regression'].fit(X_train, y_train)

models['Decision Tree'] = DecisionTreeClassifier(random_state=42)
models['Decision Tree'].fit(X_train, y_train)

models['Naive Bayes'] = GaussianNB()
models['Naive Bayes'].fit(X_train, y_train)

# Bagging Models
print("\n[2] Training Bagging Models...")
models['Random Forest'] = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
models['Random Forest'].fit(X_train, y_train)

models['Extra Trees'] = ExtraTreesClassifier(n_estimators=200, random_state=42, n_jobs=-1)
models['Extra Trees'].fit(X_train, y_train)

# Boosting Models
print("\n[3] Training Boosting Models...")
models['XGBoost'] = XGBClassifier(n_estimators=200, random_state=42, use_label_encoder=False, eval_metric='mlogloss', n_jobs=-1)
models['XGBoost'].fit(X_train, y_train)

models['LightGBM'] = LGBMClassifier(n_estimators=200, random_state=42, verbose=-1, n_jobs=-1)
models['LightGBM'].fit(X_train, y_train)

models['Gradient Boosting'] = GradientBoostingClassifier(n_estimators=100, random_state=42)
models['Gradient Boosting'].fit(X_train, y_train)

# Ensemble Models
print("\n[4] Training Ensemble Models...")
models['Voting Ensemble'] = VotingClassifier(
    estimators=[
        ('rf', RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
        ('xgb', XGBClassifier(n_estimators=200, random_state=42, use_label_encoder=False, eval_metric='mlogloss', n_jobs=-1)),
        ('lgb', LGBMClassifier(n_estimators=200, random_state=42, verbose=-1, n_jobs=-1))
    ],
    voting='soft',
    n_jobs=-1
)
models['Voting Ensemble'].fit(X_train, y_train)

# =============================================================================
# STEP 9: EVALUATE MODELS
# =============================================================================
print("\n" + "=" * 70)
print("EVALUATION - MULTIPLE TEST SCENARIOS")
print("=" * 70)

def create_test_scenarios(X_test_original, y_test):
    X_complete = X_test_original.copy()
    X_partial = add_missing_symptoms(X_test_original, missing_rate=0.5)
    X_noisy = add_noise(X_test_original, noise_rate=0.15)
    X_realistic = add_missing_symptoms(X_test_original, missing_rate=0.4)
    X_realistic = add_noise(X_realistic, noise_rate=0.1)
    return {
        'Complete': (X_complete, y_test),
        '50% Missing': (X_partial, y_test),
        '15% Noisy': (X_noisy, y_test),
        'Realistic': (X_realistic, y_test)
    }

test_scenarios = create_test_scenarios(X_test, y_test)

for model_name, model in models.items():
    results[model_name] = {}
    print(f"\n[Evaluating {model_name}]")

    for scenario_name, (X_scenario, y_scenario) in test_scenarios.items():
        y_pred = model.predict(X_scenario)
        acc = accuracy_score(y_scenario, y_pred)
        f1 = f1_score(y_scenario, y_pred, average='weighted')
        results[model_name][scenario_name] = {
            'accuracy': acc,
            'f1_score': f1
        }
        if scenario_name == 'Realistic':
            print(f"  Realistic Scenario Accuracy: {acc:.4f}")

# =============================================================================
# STEP 10: SAVE MODELS (Using joblib)
# =============================================================================
print("\n" + "=" * 70)
print("SAVING MODELS (Using joblib)")
print("=" * 70)

joblib.dump(symptom_dict, os.path.join(MODEL_DIR, 'symptom_dict.joblib'))
joblib.dump(le, os.path.join(MODEL_DIR, 'label_encoder.joblib'))
joblib.dump(all_symptoms, os.path.join(MODEL_DIR, 'all_symptoms.joblib'))
joblib.dump(list(le.classes_), os.path.join(MODEL_DIR, 'diseases.joblib'))

for model_name, model in models.items():
    safe_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    joblib.dump(model, os.path.join(MODEL_DIR, f'{safe_name}_model.joblib'))

print(f"[INFO] Models saved to: {MODEL_DIR}/")

# =============================================================================
# STEP 11: GENERATE VISUALIZATIONS
# =============================================================================
print("\n" + "=" * 70)
print("GENERATING VISUALIZATIONS")
print("=" * 70)

import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid')

# Accuracy Comparison
print("\n[1] Creating accuracy comparison chart...")
realistic_results = {k: v['Realistic']['accuracy'] for k, v in results.items()}
sorted_results = dict(sorted(realistic_results.items(), key=lambda x: x[1], reverse=True))

fig, ax = plt.subplots(figsize=(12, 8))
colors = ['#FF6B6B' if 'Boosting' in k or 'XGBoost' in k or 'LightGBM' in k else
          '#4ECDC4' if 'Bagging' in k or 'Random' in k or 'Extra' in k else
          '#45B7D1' if 'Voting' in k or 'Ensemble' in k else '#96CEB4' for k in sorted_results.keys()]

bars = ax.barh(list(sorted_results.keys()), list(sorted_results.values()), color=colors)
ax.set_xlabel('Accuracy', fontsize=12)
ax.set_title('Model Accuracy Comparison (Realistic Scenario)', fontsize=14, fontweight='bold')
ax.set_xlim(0, 1)

for bar, val in zip(bars, sorted_results.values()):
    ax.text(val + 0.02, bar.get_y() + bar.get_height()/2, f'{val:.4f}', va='center', fontsize=10)

from matplotlib.patches import Patch

legend_elements = [
    Patch(facecolor='#FF6B6B', label='Boosting'),
    Patch(facecolor='#4ECDC4', label='Bagging'),
    Patch(facecolor='#45B7D1', label='Ensemble'),
    Patch(facecolor='#96CEB4', label='Traditional')
]
ax.legend(handles=legend_elements, loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, 'accuracy_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: accuracy_comparison.png")

# Scenario Comparison
print("\n[2] Creating scenario comparison chart...")
fig, ax = plt.subplots(figsize=(14, 8))

scenario_names = ['Complete', '50% Missing', '15% Noisy', 'Realistic']
x = np.arange(len(scenario_names))
width = 0.12

top_models = sorted(results.keys(), key=lambda x: results[x]['Realistic']['accuracy'], reverse=True)[:5]

for i, model_name in enumerate(top_models):
    accuracies = [results[model_name][s]['accuracy'] for s in scenario_names]
    ax.bar(x + i*width, accuracies, width, label=model_name)

ax.set_xlabel('Test Scenario', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('Top 5 Models Across Different Test Scenarios', fontsize=14, fontweight='bold')
ax.set_xticks(x + width * 2)
ax.set_xticklabels(scenario_names)
ax.legend(loc='lower left', fontsize=8)
ax.set_ylim(0, 1.1)
plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, 'scenario_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: scenario_comparison.png")

# Category Comparison
print("\n[3] Creating category comparison chart...")
categories = {
    'Traditional': ['Logistic Regression', 'Decision Tree', 'Naive Bayes'],
    'Bagging': ['Random Forest', 'Extra Trees'],
    'Boosting': ['XGBoost', 'LightGBM', 'Gradient Boosting'],
    'Ensemble': ['Voting Ensemble']
}

cat_avg = {}
for cat, models_list in categories.items():
    cat_avg[cat] = np.mean([results[m]['Realistic']['accuracy'] for m in models_list if m in results])

fig, ax = plt.subplots(figsize=(10, 6))
colors = ['#96CEB4', '#4ECDC4', '#FF6B6B', '#45B7D1']
bars = ax.bar(cat_avg.keys(), cat_avg.values(), color=colors)
ax.set_ylabel('Average Accuracy', fontsize=12)
ax.set_title('Average Accuracy by Model Category (Realistic Scenario)', fontsize=14, fontweight='bold')
ax.set_ylim(0, 1)

for bar, val in zip(bars, cat_avg.values()):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.4f}', ha='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(IMAGE_DIR, 'category_comparison.png'), dpi=150, bbox_inches='tight')
plt.close()
print("    Saved: category_comparison.png")

# =============================================================================
# STEP 12: RESULTS SUMMARY
# =============================================================================
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)

print("\n[REALISTIC SCENARIO RESULTS]")
sorted_by_realistic = sorted(results.items(), key=lambda x: x[1]['Realistic']['accuracy'], reverse=True)
print(f"\n{'Model':<25} {'Accuracy':<12} {'F1-Score':<12}")
print("-" * 50)
for model_name, scores in sorted_by_realistic:
    print(f"{model_name:<25} {scores['Realistic']['accuracy']:.4f}      {scores['Realistic']['f1_score']:.4f}")

best_model = sorted_by_realistic[0]
print(f"\n[BEST MODEL] {best_model[0]}")
print(f"  Accuracy: {best_model[1]['Realistic']['accuracy']:.4f}")
print(f"  F1-Score: {best_model[1]['Realistic']['f1_score']:.4f}")

print("\n" + "=" * 70)
print("TRAINING COMPLETE!")
print("=" * 70)
print(f"\nModels saved to: {MODEL_DIR}/")
print(f"Images saved to: {IMAGE_DIR}/")

# =============================================================================
# STEP 13: HOW TO USE THE SAVED MODELS
# =============================================================================
print("\n" + "=" * 70)
print("USING THE SAVED MODELS")
print("=" * 70)
print("""
# To load and use a model:

import joblib
import numpy as np

# Load saved files
MODEL_DIR = '/content/content/OUTPUT/models'
symptom_dict = joblib.load(f'{MODEL_DIR}/symptom_dict.joblib')
le = joblib.load(f'{MODEL_DIR}/label_encoder.joblib')
all_symptoms = joblib.load(f'{MODEL_DIR}/all_symptoms.joblib')
diseases = joblib.load(f'{MODEL_DIR}/diseases.joblib')
model = joblib.load(f'{MODEL_DIR}/voting_ensemble_model.joblib')

# Predict disease from symptoms
def predict_disease(symptoms):
    X = np.zeros(len(symptom_dict))
    for symptom in symptoms:
        if symptom in symptom_dict:
            X[symptom_dict[symptom]] = 1

    prediction = model.predict([X])[0]
    disease = le.inverse_transform([prediction])[0]
    return disease

# Example
symptoms = ['itching', 'skin_rash', 'nodal_skin_eruptions']
result = predict_disease(symptoms)
print(f"Predicted: {result}")
""")
