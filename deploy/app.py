"""Thyroid cancer recurrence prediction API (Flask).
Endpoints:  GET /health   GET /schema   POST /predict
"""
import json
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.environ.get("MODEL_FILE", "model.joblib")   # set MODEL_FILE=model_stack.joblib to serve the stack
model = joblib.load(os.path.join(BASE, MODEL_FILE))
meta = json.load(open(os.path.join(BASE, "model_meta.json")))
MODEL_LABEL = "Stacking meta-classifier" if "stack" in MODEL_FILE else meta["model"]
FEATURES = meta["features"]
ALLOWED = meta["allowed_values"]
AGE_MIN, AGE_MAX = meta["age_range"]

app = Flask(__name__)


def validate(payload):
    """Return (clean_row_dict, list_of_error_strings)."""
    errors = []
    if not isinstance(payload, dict):
        return None, ["Request body must be a JSON object."]
    missing = [f for f in FEATURES if f not in payload]
    if missing:
        errors.append(f"Missing fields: {missing}")
    extra = [k for k in payload if k not in FEATURES]
    if extra:
        errors.append(f"Unknown fields: {extra}")
    row = {}
    for f in FEATURES:
        if f not in payload:
            continue
        v = payload[f]
        if f == "Age":
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                errors.append("Age must be a number.")
            elif not (AGE_MIN <= v <= AGE_MAX):
                errors.append(f"Age must be between {AGE_MIN} and {AGE_MAX}.")
            else:
                row[f] = float(v)
        else:
            if v not in ALLOWED[f]:
                errors.append(f"{f} must be one of {ALLOWED[f]} (got {v!r}).")
            else:
                row[f] = v
    return (row if not errors else None), errors


@app.get("/health")
def health():
    return jsonify(status="ok", model=MODEL_LABEL, n_features=len(FEATURES))


@app.get("/schema")
def schema():
    return jsonify(features=FEATURES, allowed_values=ALLOWED, age_range=[AGE_MIN, AGE_MAX])


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error="Body must be valid JSON with Content-Type: application/json."), 400
    row, errors = validate(payload)
    if errors:
        return jsonify(error="Validation failed", details=errors), 400
    X = pd.DataFrame([row])[FEATURES]
    p = float(model.predict_proba(X)[0, 1])
    label = int(p >= meta["threshold"])
    tier = "Low" if p < 0.2 else ("Medium" if p < 0.6 else "High")
    return jsonify(prediction="Recurrence" if label else "No recurrence",
                   recurrence_probability=round(p, 4), risk_tier=tier,
                   model=MODEL_LABEL)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
