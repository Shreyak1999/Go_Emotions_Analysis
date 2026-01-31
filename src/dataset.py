import ast
import os
import torch
import pandas as pd
from torch.utils.data import Dataset
from config import TRAIN_PATH, VAL_PATH, TEST_PATH, MAX_LENGTH, MODEL_NAME
from transformers import AutoTokenizer

class GoEmotionsDataset(Dataset):
    """
    PyTorch Dataset for GoEmotions multi-label emotion classification
    """
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)

        # labels are stored as string representations of lists
        self.texts = self.data['text'].tolist()
        self.labels = self.data['labels'].apply(ast.literal_eval).tolist()

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        labels = torch.tensor(self.labels[idx], dtype=torch.float)

        encoding = self.tokenizer(
            text,
            padding='max_length',
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels
        }