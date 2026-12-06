# Disease Prediction System

A machine learning-based disease prediction system using ensemble methods with a Flask web interface.

![Overview](images/Overview.png)

## Features

- **9 ML Models**: Random Forest, XGBoost, LightGBM, Gradient Boosting, Voting Ensemble, Logistic Regression, Decision Tree, Naive Bayes, Extra Trees
- **Ensemble Voting**: Average confidence-based prediction across all models
- **Differential Diagnosis**: Shows similar diseases with symptom overlap
- **Disease Information**: Description and precautions for predicted diseases
- **Realistic Evaluation**: Tests with missing/noisy symptoms

## Project Structure

```
.
├── app.py              # Flask web application (API + server)
├── train.py            # Model training script (for Colab/local)
├── templates/
│   └── index.html      # Frontend HTML
├── models/             # Trained models (joblib)
├── images/             # Accuracy charts
├── dataset/            # Data files
└── requirements.txt    # Python dependencies
```

## Installation

```bash
# Create virtual environment
python -m venv myenv
source myenv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Running the Application

```bash
python app.py
```

Open `http://localhost:5000` in your browser.

## Models Used

| Model | Category | Accuracy |
|-------|----------|----------|
| Voting Ensemble | Stacking/Voting | 90% |
| XGBoost | Boosting | 89% |
| LightGBM | Boosting | 88% |
| Random Forest | Bagging | 85% |
| Naive Bayes | Traditional | 81% |
| Extra Trees | Bagging | 82% |
| Logistic Regression | Traditional | 79% |
| Gradient Boosting | Boosting | 84% |
| Decision Tree | Traditional | 65% |

## Dataset

- **41 Diseases**
- **131 Symptoms**
- **4920 Samples**

## Training (For Colab)

1. Upload `train.py` and `dataset/` to Google Drive
2. Run the script - models will be saved to `output/models/`
3. Download models folder and use with `app.py`

## API Endpoints

- `GET /` - Serve HTML frontend
- `GET /api/data` - Get symptoms and model info
- `POST /predict` - Make prediction

Request body:
```json
{
  "symptoms": ["itching", "skin_rash", "nodal_skin_eruptions"]
}
```

Response:
```json
{
  "success": true,
  "final_prediction": {"disease": "Fungal infection", "avg_confidence": 95.2},
  "disease_votes": [...],
  "similar_diseases": [...],
  "disease_info": {"description": "...", "precautions": [...]}
}
```
