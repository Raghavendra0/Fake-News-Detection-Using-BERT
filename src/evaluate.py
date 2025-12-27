import torch
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import classification_report

MODEL_DIR = "model/fine_tuned_bert"

# Load model & tokenizer
tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
model = BertForSequenceClassification.from_pretrained(MODEL_DIR)

# Load a sample from training data for evaluation
df = pd.read_csv("data/processed/train.csv").sample(1000, random_state=42)

texts = df["text"].tolist()
labels = df["label"].tolist()

inputs = tokenizer(
    texts,
    truncation=True,
    padding=True,
    max_length=128,
    return_tensors="pt"
)

with torch.no_grad():
    outputs = model(**inputs)

preds = torch.argmax(outputs.logits, dim=1).tolist()

print("\n📊 Classification Report:\n")
print(classification_report(labels, preds))
