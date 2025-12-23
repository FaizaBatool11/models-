# # import joblib
# # import os

# # # Get the directory of this file (model_loader.py)
# # BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# # # Build the full path to the model
# # MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "xgb_model_backup.pkl")

# # try:
# #     model = joblib.load(MODEL_PATH)
# #     print("✅ Clinical model loaded successfully")
# # except Exception as e:
# #     print("❌ Error loading model:", e)

# import joblib
# import os

# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "xgb_model_backup.pkl")

# model = None

# try:
#     model = joblib.load(MODEL_PATH)
#     print("✅ Clinical model loaded successfully")
# except Exception as e:
#     print("❌ Error loading model:", e)

import joblib
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "xgb_model_v2.pkl")  # updated model

model = None

try:
    model = joblib.load(MODEL_PATH)
    print("✅ Clinical model loaded successfully")
except Exception as e:
    print("❌ Error loading model:", e)

# Optional: helper function to preprocess API inputs
def preprocess_input(data):
    """
    Ensures correct types and fills NaN with 0 (or other default).
    Order must match training:
    ['age_at_index', 'bmi', 'tumor_nodul', 'hepatitis', 
     'afp', 'afp_group', 'alk', 'days_to_last_follow_up', 'metastasis']
    """
    arr = np.array([[
        float(data.age_at_index) if data.age_at_index is not None else 0.0,
        float(data.bmi) if data.bmi is not None else 0.0,
        int(data.tumor_nodul) if data.tumor_nodul is not None else 0,
        int(data.hepatitis) if data.hepatitis is not None else 0,
        float(data.afp) if data.afp is not None else 0.0,
        int(data.afp_group) if data.afp_group is not None else 0,
        float(data.alk) if data.alk is not None else 0.0,
        int(data.days_to_last_follow_up) if data.days_to_last_follow_up is not None else 0,
        int(data.metastasis) if data.metastasis is not None else 0
    ]])
    return arr
