
import joblib
import traceback

files = [
    "fraud_detection_model.pkl",
    "fraud_threshold.pkl",
    "scaler.pkl",
    "amount_scaler.pkl",
    "feature_names.pkl"
]

for file in files:
    print("\nChecking:", file)

    try:
        obj = joblib.load(file)
        print("SUCCESS!")
        print("Object type:", type(obj).__name__)

    except Exception as e:
        print("FAILED!")
        print("Error:", repr(e))
        traceback.print_exc()
