import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template
import os

app = Flask(__name__)

MODEL_DIR = 'models'

symptom_dict = joblib.load(os.path.join(MODEL_DIR, 'symptom_dict.joblib'))
label_encoder = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.joblib'))
all_symptoms = joblib.load(os.path.join(MODEL_DIR, 'all_symptoms.joblib'))
diseases = joblib.load(os.path.join(MODEL_DIR, 'diseases.joblib'))

df_desc = pd.read_csv('dataset/symptom_Description.csv')
df_prec = pd.read_csv('dataset/symptom_precaution.csv')



disease_info = {}
for _, row in df_desc.iterrows():
    disease_info[str(row['Disease']).strip()] = {'description': str(row['Description'])}

for _, row in df_prec.iterrows():
    disease = str(row['Disease']).strip()
    precautions = []
    for i in range(1, 5):
        prec_col = f'Precaution_{i}'
        if prec_col in row and pd.notna(row[prec_col]):
            precautions.append(str(row[prec_col]))
    if disease in disease_info:
        disease_info[disease]['precautions'] = precautions
    else:
        disease_info[disease] = {'description': 'Not available', 'precautions': precautions}

df_data = pd.read_csv('dataset/dataset.csv')
disease_symptoms = {}
for _, row in df_data.iterrows():
    disease = str(row['Disease']).strip()
    if disease not in disease_symptoms:
        disease_symptoms[disease] = set()
    for col in df_data.columns[1:]:
        if pd.notna(row[col]):
            disease_symptoms[disease].add(str(row[col]).strip())

models = {
    'Random Forest': joblib.load(os.path.join(MODEL_DIR, 'random_forest_model.joblib')),
    'XGBoost': joblib.load(os.path.join(MODEL_DIR, 'xgboost_model.joblib')),
    'LightGBM': joblib.load(os.path.join(MODEL_DIR, 'lightgbm_model.joblib')),
    'Gradient Boosting': joblib.load(os.path.join(MODEL_DIR, 'gradient_boosting_model.joblib')),
    'Voting Ensemble': joblib.load(os.path.join(MODEL_DIR, 'voting_ensemble_model.joblib')),
    'Logistic Regression': joblib.load(os.path.join(MODEL_DIR, 'logistic_regression_model.joblib')),
    'Decision Tree': joblib.load(os.path.join(MODEL_DIR, 'decision_tree_model.joblib')),
    'Naive Bayes': joblib.load(os.path.join(MODEL_DIR, 'naive_bayes_model.joblib')),
    'Extra Trees': joblib.load(os.path.join(MODEL_DIR, 'extra_trees_model.joblib')),
}

model_info = {
    'Random Forest': {'category': 'Bagging', 'accuracy': 0.85, 'type': 'Ensemble - Bagging'},
    'XGBoost': {'category': 'Boosting', 'accuracy': 0.89, 'type': 'Ensemble - Boosting'},
    'LightGBM': {'category': 'Boosting', 'accuracy': 0.88, 'type': 'Ensemble - Boosting'},
    'Gradient Boosting': {'category': 'Boosting', 'accuracy': 0.84, 'type': 'Ensemble - Boosting'},
    'Voting Ensemble': {'category': 'Stacking/Voting', 'accuracy': 0.90, 'type': 'Ensemble - Voting'},
    'Logistic Regression': {'category': 'Traditional', 'accuracy': 0.79, 'type': 'Traditional'},
    'Decision Tree': {'category': 'Traditional', 'accuracy': 0.65, 'type': 'Traditional'},
    'Naive Bayes': {'category': 'Traditional', 'accuracy': 0.81, 'type': 'Traditional'},
    'Extra Trees': {'category': 'Bagging', 'accuracy': 0.82, 'type': 'Ensemble - Bagging'},
}

def calculate_similarity(symptoms1, symptoms2):
    set1 = set(symptoms1)
    set2 = set(symptoms2)
    if len(set1 | set2) == 0:
        return 0
    return len(set1 & set2) / len(set1 | set2)

def find_similar_diseases(selected_symptoms, predicted_disease, top_n=5):
    selected_set = set(selected_symptoms)
    similar_diseases = []
    
    for disease, disease_symptom_set in disease_symptoms.items():
        if disease != predicted_disease:
            similarity = calculate_similarity(selected_symptoms, disease_symptom_set)
            common_symptoms = selected_set & disease_symptom_set
            if similarity > 0:
                similar_diseases.append({
                    'disease': disease,
                    'similarity': float(round(similarity * 100, 2)),
                    'common_symptoms': list(common_symptoms),
                    'common_count': len(common_symptoms)
                })
    
    similar_diseases.sort(key=lambda x: -x['similarity'])
    return similar_diseases[:top_n]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/data')
def get_data():
    return jsonify({
        'symptoms': all_symptoms,
        'model_info': model_info
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        symptoms_input = data.get('symptoms', [])
        
        if not symptoms_input:
            return jsonify({'success': False, 'error': 'No symptoms provided'})
        
        def fuzzy_membership(severity):
            return round(severity / 10.0, 2)
        
        X = np.zeros(len(symptom_dict))
        symptom_names_only = []

        # Safely parse the incoming JSON (handles both dict arrays and string arrays)
        for item in symptoms_input:
            if isinstance(item, dict):
                symptom = item.get('name', '').strip()
                severity = item.get('severity', 5) # Default to 5/10 if missing
            else:
                symptom = str(item).strip()
                severity = 5
            
            symptom_names_only.append(symptom)
            
            if symptom in symptom_dict:
                weight = fuzzy_membership(severity)
                X[symptom_dict[symptom]] = weight

        individual_predictions = []
        
        for model_name, model in models.items():
            prediction = model.predict([X])[0]
            disease = label_encoder.inverse_transform([prediction])[0]
            
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba([X])[0]
                # Calculate penalty based on input weights
                severity_factor = np.mean(X[X > 0]) if np.any(X > 0) else 0.5
                
                # Formula: Base confidence + weight multiplier
                confidence = float(max(proba)) * 100 * (0.5 + 0.5 * severity_factor)
                confidence = min(confidence, 99.9) # Cap at 99.9%
            else:
                confidence = 100.0
            
            individual_predictions.append({
                'model': model_name,
                'disease': disease,
                'confidence': float(round(confidence, 2)),
                'category': model_info[model_name]['category']
            })
        
        disease_confidences = {}
        for pred in individual_predictions:
            disease = pred['disease']
            if disease not in disease_confidences:
                disease_confidences[disease] = []
            disease_confidences[disease].append(pred['confidence'])
        
        disease_votes = []
        for disease, confidences in disease_confidences.items():
            avg_confidence = sum(confidences) / len(confidences)
            
            disease_votes.append({
                'disease': disease,
                'model_count': len(confidences),
                'avg_confidence': float(round(avg_confidence, 2))
            })
        
        disease_votes.sort(key=lambda x: (-x['model_count'], -x['avg_confidence']))
        
        final_prediction = disease_votes[0]
        final_disease = final_prediction['disease']
        
        similar_diseases = find_similar_diseases(symptom_names_only, final_disease, top_n=5)
        disease_info_data = disease_info.get(final_disease, {'description': 'Not available', 'precautions': []})
        
        return jsonify({
            'success': True,
            'individual_predictions': individual_predictions,
            'disease_votes': disease_votes,
            'final_prediction': final_prediction,
            'similar_diseases': similar_diseases,
            'disease_info': disease_info_data
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
