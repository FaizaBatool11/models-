from pydantic import BaseModel

class ClinicalInput(BaseModel):
    age_at_index: float
    bmi: float
    tumor_nodul: int
    hepatitis: int
    afp: float
    afp_group: int
    alk: float
    days_to_last_follow_up: int
    metastasis: int   # ✅ make sure this is here

class PredictionResponse(BaseModel):
    predicted_class: int
    confidence: float
