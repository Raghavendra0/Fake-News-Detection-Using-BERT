from fastapi import FastAPI
from pydantic import BaseModel
from src.predict import predict

# Initialize FastAPI app
app = FastAPI(
    title="Fake News Detection API",
    description="BERT-based Fake News Classification",
    version="1.0"
)

# Request schema
class NewsRequest(BaseModel):
    text: str

# Health check
@app.get("/")
def health_check():
    return {"status": "API is running"}

# Prediction endpoint
@app.post("/predict")
def predict_news(request: NewsRequest):
    result = predict(request.text)
    return {
        "prediction": result
    }
