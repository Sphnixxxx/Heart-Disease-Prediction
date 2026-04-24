# 🫀 Heart Disease Prediction

A machine learning pipeline that classifies heart disease presence using clinical features. Three models are compared — Logistic Regression, Random Forest, and Gradient Boosting — with the best model selected automatically and saved for deployment.

---

## 📁 Project Structure

```
health/
├── data/
│   └── heart.csv              # Input dataset
├── models/
│   ├── images/
│   │   ├── roc_curve.png      # ROC curves for all models
│   │   ├── confusion_matrix.png
│   │   └── feature_importance.png
│   ├── best_model_*.pkl       # Saved best model (joblib)
│   └── config.json            # Model config & metrics
├── notebook/
│   └── eda.ipynb              # Exploratory Data Analysis
└── src/
    └── train.py               # Training pipeline
```

---

## 📊 Dataset

**File:** `data/heart.csv`  
**Target column:** `target` (0 = No Disease, 1 = Disease)

| Feature Group | Features |
|---|---|
| Continuous | `age`, `restingBP`, `serumcholestrol`, `maxheartrate`, `oldpeak`, `noofmajorvessels` |
| Binary | `gender`, `fastingbloodsugar`, `exerciseangia` |
| Categorical | `chestpain`, `restingrelectro`, `slope` |

---

## ⚙️ Pipeline

1. **Preprocessing**
   - Continuous features: median imputation + standard scaling
   - Binary features: mode imputation
   - Categorical features: mode imputation + one-hot encoding

2. **Models Trained**
   - Logistic Regression (`class_weight='balanced'`)
   - Random Forest (`n_estimators=200`, `class_weight='balanced'`)
   - Gradient Boosting (`n_estimators=200`, `learning_rate=0.05`, `max_depth=3`)

3. **Evaluation**
   - 5-fold Stratified Cross-Validation (ROC-AUC & F1)
   - Final evaluation on 20% holdout test set

4. **Selection**
   - Best model chosen by holdout ROC-AUC and saved as `.pkl`

---

## 📈 Results

| Model | ROC-AUC | F1 |
|---|---|---|
| Logistic Regression | 0.997 | 0.9827 |
| **Random Forest** ✅ | **1.000** | 0.9929 |
| Gradient Boosting | 0.999 | 0.9957 |

> **Best Model: Random Forest** — achieved a perfect AUC of 1.000 on the holdout set with 0 false negatives (Disease class).

### ROC Curves
![ROC Curves](models/images/roc_curve.png)

### Confusion Matrices
![Confusion Matrices](models/images/confusion_matrix.png)

### Feature Importance (Random Forest)
![Feature Importance](models/images/feature_importance.png)

Top predictive features: `restingBP`, `slope`, `chestpain`, `noofmajorvessels`, `serumcholestrol`.

---

## 🚀 Getting Started

### 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### 2. Run Training

```bash
python src/train.py
```

This will:
- Train all three models with cross-validation
- Save the best model to `models/best_model_*.pkl`
- Save performance charts to `models/images/`
- Write `models/config.json` with metrics and feature config

### 3. Load the Saved Model

```python
import joblib
import pandas as pd

pipe = joblib.load("models/best_model_random_forest.pkl")

# Example prediction
sample = pd.DataFrame([{
    "age": 55, "restingBP": 140, "serumcholestrol": 250,
    "maxheartrate": 150, "oldpeak": 1.5, "noofmajorvessels": 1,
    "gender": 1, "fastingbloodsugar": 0, "exerciseangia": 1,
    "chestpain": 2, "restingrelectro": 0, "slope": 1
}])

prediction = pipe.predict(sample)
probability = pipe.predict_proba(sample)[:, 1]
print(f"Prediction: {'Disease' if prediction[0] else 'No Disease'}")
print(f"Probability: {probability[0]:.3f}")
```

---

## 📄 Config Output

After training, `models/config.json` contains:

```json
{
    "best_model": "Random Forest",
    "roc_auc": 1.0,
    "f1": ...,
    "features": {
        "continuous": ["age", "restingBP", ...],
        "binary": ["gender", "fastingbloodsugar", "exerciseangia"],
        "categorical": ["chestpain", "restingrelectro", "slope"]
    },
    "random_state": 42
}
```

---

## 🔬 Exploratory Data Analysis

See `notebook/eda.ipynb` for distribution plots, correlation analysis, and class balance exploration.

---

## 📝 Notes

- All models use `random_state=42` for reproducibility.
- Class imbalance is handled via `class_weight='balanced'` where supported.
- The pipeline is fully scikit-learn compatible — preprocessing and model are bundled in a single `Pipeline` object for safe deployment.
