import pandas as pd
import os

RAW_PATH = "data/raw"
PROCESSED_PATH = "data/processed"

os.makedirs(PROCESSED_PATH, exist_ok=True)

def preprocess_train(file_name):
    df = pd.read_csv(f"{RAW_PATH}/{file_name}")

    print(f"\nTrain columns: {df.columns}")

    # text column
    possible_text_cols = ["text", "content", "statement", "article", "body"]
    text_col = next(col for col in possible_text_cols if col in df.columns)

    # label column
    possible_label_cols = ["label", "class", "target"]
    label_col = next(col for col in possible_label_cols if col in df.columns)

    df = df[[text_col, label_col]]
    df.columns = ["text", "label"]
    df.dropna(inplace=True)

    df.to_csv(f"{PROCESSED_PATH}/train.csv", index=False)
    print("✅ Processed train.csv successfully")


def preprocess_test(file_name):
    df = pd.read_csv(f"{RAW_PATH}/{file_name}")

    print(f"\nTest columns: {df.columns}")

    possible_text_cols = ["text", "content", "statement", "article", "body"]
    text_col = next(col for col in possible_text_cols if col in df.columns)

    df = df[[text_col]]
    df.columns = ["text"]
    df.dropna(inplace=True)

    df.to_csv(f"{PROCESSED_PATH}/test.csv", index=False)
    print("✅ Processed test.csv successfully")


preprocess_train("train.csv")
preprocess_test("test.csv")
