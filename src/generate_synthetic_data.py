"""
generate_synthetic_data.py
============================
يولّد بيانات مصطنعة (synthetic) واقعية لتدريب نموذج الفحص المبكر.

⚠️ هذه بيانات مصطنعة بالكامل، مش بيانات حقيقية لأطفال.
تم تصميم توزيعاتها بناءً على مؤشرات موثقة بأدبيات الفحص المبكر للتوحد
(مثل أدوات M-CHAT-R وما شابهها) لغرض بناء نموذج أولي (proof of concept) فقط.
"""

import numpy as np
import pandas as pd
import os


def generate_data(n=500, seed=42, out_path="data/synthetic_screening_data.csv"):
    np.random.seed(seed)

    data = {
        "child_id": range(1, n + 1),
        "age_months": np.random.randint(12, 48, n),
        "eye_contact_freq_per_min": np.round(np.random.gamma(4, 1.2, n), 2),
        "name_response_rate": np.round(np.random.beta(5, 2, n), 2),
        "repetitive_movements_count": np.random.poisson(1.5, n),
        "joint_attention_rate": np.round(np.random.beta(4, 3, n), 2),
        "avg_focus_duration_sec": np.round(np.random.gamma(3, 8, n), 1),
        "social_smile_freq_per_min": np.round(np.random.gamma(2, 0.8, n), 2),
    }
    df = pd.DataFrame(data)

    def risk_score(row):
        score = 0
        if row["eye_contact_freq_per_min"] < 2.5:
            score += 2.5
        if row["name_response_rate"] < 0.4:
            score += 3
        if row["repetitive_movements_count"] >= 3:
            score += 2
        if row["joint_attention_rate"] < 0.3:
            score += 2.5
        if row["social_smile_freq_per_min"] < 0.5:
            score += 1.5
        score += np.random.normal(0, 1.5)
        return score

    df["risk_score_raw"] = df.apply(risk_score, axis=1)
    threshold = df["risk_score_raw"].quantile(0.78)
    df["flagged_for_screening"] = (df["risk_score_raw"] > threshold).astype(int)
    df = df.drop(columns=["risk_score_raw"])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"تم توليد {n} سجل وحفظهم بـ {out_path}")
    print(f"نسبة المصنفين للفحص الإضافي: {round(df.flagged_for_screening.mean()*100,1)}%")
    return df


if __name__ == "__main__":
    generate_data()
