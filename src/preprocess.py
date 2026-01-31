import ast
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    TRAIN_PATH,
    VAL_PATH,
    TEST_PATH,
    RANDOM_STATE,
)

# ----------------------------
# Constants
# ----------------------------
EMOTION_COLUMNS = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval', 'caring',
    'confusion', 'curiosity', 'desire', 'disappointment', 'disapproval',
    'disgust', 'embarrassment', 'excitement', 'fear', 'gratitude', 'grief',
    'joy', 'love', 'nervousness', 'optimism', 'pride', 'realization',
    'relief', 'remorse', 'sadness', 'surprise', 'neutral'
]


# ----------------------------
# Load raw GoEmotions data
# ----------------------------
def load_data(file_path: Path) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"Raw data file not found: {file_path}")

    df = pd.read_csv(file_path)
    print(f"Loaded raw data: {df.shape}")

    return df


# ----------------------------
# Convert one-hot labels → list of emotions
# ----------------------------
def encode_labels(df: pd.DataFrame) -> pd.DataFrame:
    missing_cols = [c for c in EMOTION_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing emotion columns: {missing_cols}")

    def extract_emotions(row):
        return [emotion for emotion in EMOTION_COLUMNS if row[emotion] == 1]

    df["labels"] = df.apply(extract_emotions, axis=1)

    # Keep only what we need
    df = df[["text", "labels"]]

    print("Label encoding completed")
    return df


# ----------------------------
# Train / Val / Test split
# ----------------------------
def split_data(df: pd.DataFrame):
    if len(df) < 10:
        raise ValueError(f"Dataset too small to split: {len(df)} rows")

    train_df, temp_df = train_test_split(
        df,
        test_size=0.2,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.5,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    print(f"Train size: {len(train_df)}")
    print(f"Val size:   {len(val_df)}")
    print(f"Test size:  {len(test_df)}")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


# ----------------------------
# Save processed files
# ----------------------------
def save_data(train_df, val_df, test_df):
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(TRAIN_PATH, index=False)
    val_df.to_csv(VAL_PATH, index=False)
    test_df.to_csv(TEST_PATH, index=False)

    print("Processed files saved:")
    print(f"  {TRAIN_PATH}")
    print(f"  {VAL_PATH}")
    print(f"  {TEST_PATH}")


# ----------------------------
# Main
# ----------------------------
def main():
    print("Loading data...")
    df = load_data(RAW_DATA_DIR)
    

    print("Encoding labels...")
    df = encode_labels(df)

    print("Splitting data...")
    train_df, val_df, test_df = split_data(df)

    print("Saving processed data...")
    save_data(train_df, val_df, test_df)

    print("Preprocessing completed successfully ✅")


if __name__ == "__main__":
    main()