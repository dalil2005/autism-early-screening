"""
train_model.py
================
يدرب نموذج Logistic Regression للفحص المبكر ويحفظه.
"""

import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score


def train(data_path="data/synthetic_screening_data.csv",
          model_dir="models"):
    df = pd.read_csv(data_path)
    X = df.drop(columns=["child_id", "flagged_for_screening"])
    y = df["flagged_for_screening"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # class_weight='balanced': نفضل recall أعلى (نقل قدر ما نفوّت حالات مرشحة للفحص)
    model = LogisticRegression(class_weight="balanced", random_state=42)
    model.fit(X_train_s, y_train)

    y_pred = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]

    print("=== تقرير الأداء ===")
    print(classification_report(y_test, y_pred))
    print("ROC-AUC:", round(roc_auc_score(y_test, y_proba), 3))

    coefs = pd.Series(model.coef_[0], index=X.columns).sort_values(
        key=abs, ascending=False
    )
    print("\n=== أهم العوامل المؤثرة ===")
    print(coefs.to_string())

    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(model_dir, "screening_model.pkl"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
    joblib.dump(list(X.columns), os.path.join(model_dir, "feature_names.pkl"))
    print(f"\nتم حفظ النموذج بـ {model_dir}/")

    return model, scaler


if __name__ == "__main__":
    train()
