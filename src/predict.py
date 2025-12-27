import torch
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_DIR = "model/fine_tuned_bert"

# Load tokenizer and model ONCE
tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
model = BertForSequenceClassification.from_pretrained(MODEL_DIR)

# Put model in evaluation mode
model.eval()

def predict(text: str) -> str:
    """
    Predict whether a news article is Fake or Real
    """

    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(**inputs)

    predicted_label = torch.argmax(outputs.logits, dim=1).item()

    return "Fake News" if predicted_label == 1 else "Real News"
    