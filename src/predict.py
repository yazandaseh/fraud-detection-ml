import joblib
import pandas as pd

print("Running fraud prediction...")

def predict_transaction():
    model = joblib.load("models/fraud_model.pkl")

    transaction = {
        "transaction_amount": 1200.00,
        "customer_age": 22,
        "account_age_days": 14,
        "num_previous_transactions": 1,
        "is_foreign_transaction": 1,
        "is_high_risk_country": 1,
        "is_night_transaction": 1
    }

    df = pd.DataFrame([transaction])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    print("Transaction Data:")
    print(transaction)

    if prediction == 1:
        print("\nResult: FRAUD RISK DETECTED")
    else:
        print("\nResult: Transaction appears safe")

    print(f"Fraud Probability: {probability:.2%}")

if __name__ == "__main__":
    predict_transaction()