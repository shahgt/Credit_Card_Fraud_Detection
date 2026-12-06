
import joblib

model = joblib.load("fraud_detection_model.pkl")
threshold = joblib.load("fraud_threshold.pkl")
scaler = joblib.load("scaler.pkl")
amount_scaler = joblib.load("amount_scaler.pkl")
features = joblib.load("feature_names.pkl")

print("MODEL DETAILS")
print("-------------------------")

print("Model type:", type(model).__name__)
print("Expected features:", model.n_features_in_)

print("\nThreshold:", threshold)

print("\nScaler features:", scaler.n_features_in_)
print("Amount scaler features:", amount_scaler.n_features_in_)

print("\nFeature count:", len(features))
print("Feature names:", features)

print("\nMODEL VERIFICATION COMPLETED!")

import joblib

model = joblib.load("fraud_detection_model.pkl")
threshold = joblib.load("fraud_threshold.pkl")
scaler = joblib.load("scaler.pkl")
amount_scaler = joblib.load("amount_scaler.pkl")

print("MODEL:", type(model).__name__)

print("\nSELECTED THRESHOLD:")
print(threshold)

print("\nSCALER MEAN:")
print(scaler.mean_)

print("\nSCALER SCALE:")
print(scaler.scale_)

print("\nAMOUNT SCALER MEAN:")
print(amount_scaler.mean_)

print("\nAMOUNT SCALER SCALE:")
print(amount_scaler.scale_)
import joblib

threshold = joblib.load("fraud_threshold.pkl")
features = joblib.load("feature_names.pkl")

print("Selected Fraud Threshold:", threshold)
print("Total Model Features:", len(features))
print("First Feature:", features[0])
print("Last Feature:", features[-1])