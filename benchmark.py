# benchmark.py
# Compares a baseline, logistic regression, and gradient boosting on the
# breast cancer dataset using stratified 5-fold cross-validation.
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
print(f"Samples: {X.shape[0]} | Features: {X.shape[1]} | Positive rate: {y.mean():.3f}\n")

models = {
    "Majority-class baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
    "Gradient boosting": GradientBoostingClassifier(random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
scoring = ["roc_auc", "accuracy"]

rows = []
for name, model in models.items():
    res = cross_validate(model, X, y, cv=cv, scoring=scoring)
    rows.append({
        "model": name,
        "roc_auc_mean": res["test_roc_auc"].mean(),
        "roc_auc_std": res["test_roc_auc"].std(),
        "accuracy_mean": res["test_accuracy"].mean(),
        "accuracy_std": res["test_accuracy"].std(),
    })

results = pd.DataFrame(rows).round(4)
print("5-fold stratified cross-validation results")
print(results.to_string(index=False))
results.to_csv("cv_results.csv", index=False)

# Error analysis on a single held-out split
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)
best = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
best.fit(X_tr, y_tr)
pred = best.predict(X_te)

wrong = X_te[pred != y_te].copy()
wrong["true_label"] = y_te[pred != y_te]
wrong["predicted_label"] = pred[pred != y_te]

print(f"\nHoldout errors (logistic regression): {len(wrong)} of {len(y_te)}")
wrong[["mean radius", "mean texture", "true_label", "predicted_label"]].to_csv(
    "holdout_errors.csv", index=False
)
print("Wrote cv_results.csv and holdout_errors.csv")