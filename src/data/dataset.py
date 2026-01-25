"""
Dataset loading and processing for text classification.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, List, Dict
import numpy as np
from collections import Counter
import os
import urllib.request
import tarfile
import csv

from ..utils.preprocessing import TextPreprocessor, build_vocabulary, texts_to_sequences


class TextClassificationDataset(Dataset):
    """Base class for text classification datasets."""

    def __init__(
        self,
        texts: List[List[int]],
        labels: List[int],
        max_length: int = 256
    ):
        """
        Initialize the dataset.

        Args:
            texts: List of tokenized and indexed texts
            labels: List of labels
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        text = self.texts[idx]
        label = self.labels[idx]

        # Pad or truncate
        if len(text) < self.max_length:
            text = text + [0] * (self.max_length - len(text))
        else:
            text = text[:self.max_length]

        return torch.tensor(text, dtype=torch.long), torch.tensor(label, dtype=torch.long)
