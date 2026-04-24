import os
import warnings
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')

# =========================================================
# CONFIG
# =========================================================
RANDOM_STATE = 42
sns.set_theme(style='whitegrid', palette='muted', font_scale=1.1)

# =========================================================
# FOLDERS
# =========================================================
BASE_DIR = "models"
IMG_DIR = os.path.join(BASE_DIR, "images")

os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

# =========================================================
# 1. LOAD DATA
# =========================================================
df = pd.read_csv("data/heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

# =========================================================
# 2. SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)

print(f"Train: {X_train.shape} | Test: {X_test.shape}")

# =========================================================
# 3. FEATURE GROUPS
# =========================================================
continuous_features = [
    "age", "restingBP", "serumcholestrol",
    "maxheartrate", "oldpeak","noofmajorvessels"
]

binary_features = [
    "gender", "fastingbloodsugar", "exerciseangia"
]

categorical_features = [
    "chestpain", "restingrelectro", "slope"
]

# =========================================================
# 4. PIPELINES
# =========================================================
continuous_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

binary_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent'))
])

categorical_pipe = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('cont', continuous_pipe, continuous_features),
    ('bin', binary_pipe, binary_features),
    ('cat', categorical_pipe, categorical_features),
])

print("Preprocessor ready")

# =========================================================
# 5. MODELS
# =========================================================
models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE
    ),
    'Random Forest': RandomForestClassifier(
        n_estimators=200, class_weight='balanced', random_state=RANDOM_STATE
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=3, random_state=RANDOM_STATE
    ),
}

pipelines = {
    name: Pipeline([('prep', preprocessor), ('clf', clf)])
    for name, clf in models.items()
}

print("Pipelines ready")

# =========================================================
# 6. CROSS VALIDATION
# =========================================================
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

cv_results = []

for name, pipe in pipelines.items():
    roc_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='roc_auc')
    f1_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='f1')

    cv_results.append({
        'Model': name,
        'ROC-AUC mean': roc_scores.mean(),
        'ROC-AUC std': roc_scores.std(),
        'F1 mean': f1_scores.mean(),
        'F1 std': f1_scores.std(),
    })

    print(f"{name:<20} ROC-AUC {roc_scores.mean():.4f} ± {roc_scores.std():.4f} | F1 {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")

cv_df = pd.DataFrame(cv_results).set_index('Model')

# =========================================================
# 7. TEST EVALUATION
# =========================================================
test_results = {}

for name, pipe in pipelines.items():
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    test_results[name] = {
        'pipe': pipe,
        'y_pred': y_pred,
        'y_proba': y_proba,
        'roc_auc': roc_auc_score(y_test, y_proba),
        'f1': f1_score(y_test, y_pred)
    }

test_df = pd.DataFrame({
    name: {'ROC-AUC': v['roc_auc'], 'F1': v['f1']}
    for name, v in test_results.items()
}).T

print("\n=== HOLDOUT RESULTS ===")
print(test_df)

# =========================================================
# 8. ROC CURVE 
# =========================================================
colors = ['#4C72B0', '#DD8452', '#55A868']

fig, ax = plt.subplots(figsize=(8, 6))

for (name, res), color in zip(test_results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    ax.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f})", color=color)

ax.plot([0, 1], [0, 1], 'k--')
ax.set_title("ROC Curves")
ax.legend()

roc_path = os.path.join(IMG_DIR, "roc_curve.png")
plt.savefig(roc_path, dpi=150, bbox_inches="tight")
plt.show()

# =========================================================
# 9. CONFUSION MATRIX 
# =========================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, (name, res) in zip(axes, test_results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    ConfusionMatrixDisplay(cm, display_labels=['No Disease','Disease']).plot(
        ax=ax, cmap='Blues', colorbar=False
    )
    ax.set_title(name)

cm_path = os.path.join(IMG_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150, bbox_inches="tight")
plt.show()

# =========================================================
# 10. BEST MODEL
# =========================================================
best_name = test_df['ROC-AUC'].idxmax()
best_pipe = test_results[best_name]['pipe']

print(f"\nBest model: {best_name}")

# =========================================================
# 11. SAVE MODEL
# =========================================================
model_path = os.path.join(BASE_DIR, f"best_model_{best_name.replace(' ', '_').lower()}.pkl")
joblib.dump(best_pipe, model_path)

# =========================================================
# 12. SAVE CONFIG FILE
# =========================================================
config = {
    "best_model": best_name,
    "roc_auc": float(test_df.loc[best_name, "ROC-AUC"]),
    "f1": float(test_df.loc[best_name, "F1"]),
    "features": {
        "continuous": continuous_features,
        "binary": binary_features,
        "categorical": categorical_features
    },
    "random_state": RANDOM_STATE
}

config_path = os.path.join(BASE_DIR, "config.json")
with open(config_path, "w") as f:
    json.dump(config, f, indent=4)

print(f"Model saved at: {model_path}")
print(f"Config saved at: {config_path}")

# =========================================================
# 13. FEATURE IMPORTANCE 
# =========================================================
prep = best_pipe.named_steps['prep']
clf = best_pipe.named_steps['clf']

ohe = prep.named_transformers_['cat'].named_steps['ohe']
ohe_names = ohe.get_feature_names_out(categorical_features)

feature_names = continuous_features + binary_features + list(ohe_names)

if hasattr(clf, 'feature_importances_'):
    importances = clf.feature_importances_
    label = 'Feature Importance'
elif hasattr(clf, 'coef_'):
    importances = np.abs(clf.coef_[0])
    label = '|Coefficient|'
else:
    importances = None

if importances is not None:
    fi_df = pd.Series(importances, index=feature_names).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    fi_df.plot(kind='barh', ax=ax, color='#4C72B0')

    ax.set_title(f'{label} — {best_name}')

    feat_path = os.path.join(IMG_DIR, "feature_importance.png")
    plt.savefig(feat_path, dpi=150, bbox_inches="tight")

    plt.show()