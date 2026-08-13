"""
predict.py
===========
يحمّل النموذج المدرّب ويعطي احتمال الترشيح للفحص الإضافي
بناءً على مؤشرات مستخرجة (من فيديو أو مدخلة يدوياً).

⚠️ الخرج هون "احتمال ترشيح لفحص إضافي" فقط - مش تشخيص طبي نهائي بأي شكل.
النتيجة يجب أن تراجَع دائماً من طرف مختص.
"""

import joblib
import pandas as pd
import argparse
import json


def load_artifacts(model_dir="models"):
    model = joblib.load(f"{model_dir}/screening_model.pkl")
    scaler = joblib.load(f"{model_dir}/scaler.pkl")
    feature_names = joblib.load(f"{model_dir}/feature_names.pkl")
    return model, scaler, feature_names


def predict_single(features: dict, model_dir="models") -> dict:
    model, scaler, feature_names = load_artifacts(model_dir)
    row = pd.DataFrame([features])[feature_names]
    row_scaled = scaler.transform(row)
    proba = model.predict_proba(row_scaled)[0][1]
    flag = int(proba >= 0.5)

    return {
        "screening_probability": round(float(proba), 3),
        "flagged_for_further_screening": bool(flag),
        "disclaimer": "هذا مؤشر أولي فقط وليس تشخيصاً طبياً. يرجى مراجعة مختص مؤهل.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features_json", required=True,
                         help='مثال: \'{"age_months":30,"eye_contact_freq_per_min":2.1,...}\'')
    args = parser.parse_args()

    features = json.loads(args.features_json)
    result = predict_single(features)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
