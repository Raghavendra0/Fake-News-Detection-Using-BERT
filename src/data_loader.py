import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path):
    df = pd.read_csv(path)
    df = df[['text', 'label']]
    df.dropna(inplace=True)
    return df

def split_data(df, test_size=0.1):
    return train_test_split(
        df['text'].tolist(),
        df['label'].tolist(),
        test_size=test_size,
        random_state=42
    )
