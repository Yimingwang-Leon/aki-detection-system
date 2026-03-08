import joblib

model = joblib.load('saved_models/aki_model.pkl')
print("Model loaded successfully.")
print(model)