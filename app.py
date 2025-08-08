from flask import Flask, request, render_template
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model & features
model = joblib.load("fraud_model_rf.pkl")
feature_names = joblib.load("model_features.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Map user-friendly names to internal types
        type_mapping = {
            "Cash Withdrawal": "CASH_OUT",
            "Bill Payment": "PAYMENT",
            "Money Transfer": "TRANSFER",
            "Debit Transaction": "DEBIT"
        }

        transaction_type_label = request.form['type']
        transaction_type = type_mapping.get(transaction_type_label, transaction_type_label)

        amount = float(request.form['amount'])
        threshold = float(request.form.get('threshold', 0.5))

        def safe_float(field):
            value = request.form.get(field, '0')
            return float(value) if value.strip() != '' else 0.0

        oldbalanceOrg = safe_float('oldbalanceOrg')
        newbalanceOrig = safe_float('newbalanceOrig')
        oldbalanceDest = safe_float('oldbalanceDest')
        newbalanceDest = safe_float('newbalanceDest')

        # Encode transaction type
        type_features = {f: 0 for f in feature_names if f.startswith('type_')}
        selected_type = f"type_{transaction_type}"
        if selected_type in type_features:
            type_features[selected_type] = 1

        # Build input dict
        data_dict = {
            'amount': amount,
            'oldbalanceOrg': oldbalanceOrg,
            'newbalanceOrig': newbalanceOrig,
            'oldbalanceDest': oldbalanceDest,
            'newbalanceDest': newbalanceDest,
            **type_features
        }

        # Fill any missing features
        for col in feature_names:
            data_dict.setdefault(col, 0.0)

        df = pd.DataFrame([data_dict])[feature_names]
        prob = model.predict_proba(df)[0][1]
        prediction = 1 if prob >= threshold else 0

        output = (
            f"\u26a0\ufe0f Fraudulent Transaction Detected (Risk: {prob:.2%})"
            if prediction == 1 else
            f"\u2705 Legitimate Transaction (Risk: {prob:.2%})"
        )

        return render_template('result.html', prediction=output, inputs=data_dict)

    except Exception as e:
        return render_template('result.html', prediction=f"Error: {str(e)}", inputs=None)

if __name__ == "__main__":
    app.run(debug=True)
