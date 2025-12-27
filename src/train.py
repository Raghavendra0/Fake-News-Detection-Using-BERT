import os
import torch
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.model_selection import train_test_split

# ---------------- CONFIG ----------------
MODEL_NAME = "bert-base-uncased"
OUTPUT_DIR = "model/fine_tuned_bert"
MAX_LEN = 128
BATCH_SIZE = 8
EPOCHS = 1

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("🚀 Starting training pipeline...")

# ---------------- LOAD DATA ----------------
df = pd.read_csv("data/processed/train.csv")
df = df.sample(6000, random_state=42)

print(f"Dataset size: {len(df)}")
print("Label distribution:")
print(df["label"].value_counts())

X_train, X_val, y_train, y_val = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.1,
    random_state=42,
    stratify=df["label"]
)

# ---------------- TOKENIZER ----------------
print("🔤 Loading tokenizer...")
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

def tokenize(texts):
    return tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=MAX_LEN
    )

train_encodings = tokenize(X_train)
val_encodings = tokenize(X_val)

# ---------------- DATASET ----------------
class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = NewsDataset(train_encodings, y_train)
val_dataset = NewsDataset(val_encodings, y_val)

# ---------------- MODEL ----------------
print("🧠 Loading BERT model...")
model = BertForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

# ---------------- TRAINING ARGS ----------------
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,
    num_train_epochs=EPOCHS,
    logging_steps=50,
    logging_dir="./logs"
)


# ---------------- TRAINER ----------------
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)

# ---------------- TRAIN ----------------
print("🔥 Training started...")
trainer.train()

# ---------------- FORCE SAVE ----------------
print("💾 Saving model...")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("✅ TRAINING COMPLETE. MODEL SAVED SUCCESSFULLY.")
