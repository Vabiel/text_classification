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


class IMDbDataset:
    """IMDb movie reviews dataset for sentiment analysis."""

    def __init__(
        self,
        data_dir: str = './data/imdb',
        max_vocab_size: int = 25000,
        max_length: int = 256,
        min_freq: int = 2
    ):
        """
        Initialize IMDb dataset.

        Args:
            data_dir: Directory to store/load data
            max_vocab_size: Maximum vocabulary size
            max_length: Maximum sequence length
            min_freq: Minimum frequency for vocabulary
        """
        self.data_dir = data_dir
        self.max_vocab_size = max_vocab_size
        self.max_length = max_length
        self.min_freq = min_freq

        self.preprocessor = TextPreprocessor(
            lowercase=True,
            remove_html=True,
            remove_special_chars=True
        )

        self.vocab = None
        self.class_names = ['Negative', 'Positive']
        self.num_classes = 2

    def load_data(self) -> Tuple[List[str], List[int], List[str], List[int]]:
        """
        Load IMDb dataset using HuggingFace datasets.

        Returns:
            train_texts, train_labels, test_texts, test_labels
        """
        try:
            from datasets import load_dataset
            print("Loading IMDb dataset from HuggingFace...")

            dataset = load_dataset('imdb')

            train_texts = dataset['train']['text']
            train_labels = dataset['train']['label']
            test_texts = dataset['test']['text']
            test_labels = dataset['test']['label']

            print(f"Loaded {len(train_texts)} training samples and {len(test_texts)} test samples")

            return train_texts, train_labels, test_texts, test_labels

        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Generating synthetic data for demonstration...")
            return self._generate_synthetic_data()

    def _generate_synthetic_data(self) -> Tuple[List[str], List[int], List[str], List[int]]:
        """Generate synthetic data for demonstration purposes."""
        positive_templates = [
            "This movie was absolutely wonderful. I loved every moment of it.",
            "A fantastic film with great acting and beautiful cinematography.",
            "One of the best movies I've ever seen. Highly recommended!",
            "Amazing story, incredible performances, and perfect direction.",
            "This is a masterpiece of cinema. Truly brilliant work.",
        ]
        negative_templates = [
            "This movie was terrible. I wasted my time watching it.",
            "A disappointing film with poor acting and weak plot.",
            "One of the worst movies I've ever seen. Avoid at all costs.",
            "Boring story, bad performances, and terrible direction.",
            "This is a disaster of a film. Completely unwatchable.",
        ]

        np.random.seed(42)
        train_texts, train_labels = [], []
        test_texts, test_labels = [], []

        for _ in range(1000):
            if np.random.random() > 0.5:
                train_texts.append(np.random.choice(positive_templates))
                train_labels.append(1)
            else:
                train_texts.append(np.random.choice(negative_templates))
                train_labels.append(0)

        for _ in range(200):
            if np.random.random() > 0.5:
                test_texts.append(np.random.choice(positive_templates))
                test_labels.append(1)
            else:
                test_texts.append(np.random.choice(negative_templates))
                test_labels.append(0)

        return train_texts, train_labels, test_texts, test_labels

    def prepare_data(self) -> Tuple[TextClassificationDataset, TextClassificationDataset, Dict]:
        """
        Prepare the dataset for training.

        Returns:
            train_dataset, test_dataset, vocab
        """
        train_texts, train_labels, test_texts, test_labels = self.load_data()

        print("Tokenizing texts...")
        train_tokenized = self.preprocessor.process_batch(train_texts)
        test_tokenized = self.preprocessor.process_batch(test_texts)

        print("Building vocabulary...")
        self.vocab = build_vocabulary(
            train_tokenized,
            max_vocab_size=self.max_vocab_size,
            min_freq=self.min_freq
        )
        print(f"Vocabulary size: {len(self.vocab)}")

        print("Converting to sequences...")
        train_sequences = texts_to_sequences(
            train_tokenized, self.vocab, max_length=self.max_length
        )
        test_sequences = texts_to_sequences(
            test_tokenized, self.vocab, max_length=self.max_length
        )

        train_dataset = TextClassificationDataset(
            train_sequences, train_labels, self.max_length
        )
        test_dataset = TextClassificationDataset(
            test_sequences, test_labels, self.max_length
        )

        return train_dataset, test_dataset, self.vocab


class TextDataModule:
    """Data module for handling text classification datasets."""

    def __init__(
        self,
        dataset_name: str = 'imdb',
        batch_size: int = 64,
        max_vocab_size: int = 25000,
        max_length: int = 256,
        num_workers: int = 0
    ):
        """
        Initialize the data module.

        Args:
            dataset_name: Name of the dataset ('imdb' or 'agnews')
            batch_size: Batch size for data loaders
            max_vocab_size: Maximum vocabulary size
            max_length: Maximum sequence length
            num_workers: Number of workers for data loading
        """
        self.dataset_name = dataset_name.lower()
        self.batch_size = batch_size
        self.num_workers = num_workers

        if self.dataset_name == 'imdb':
            self.dataset = IMDbDataset(
                max_vocab_size=max_vocab_size,
                max_length=max_length
            )
        elif self.dataset_name == 'agnews':
            self.dataset = AGNewsDataset(
                max_vocab_size=max_vocab_size,
                max_length=max_length if max_length else 128
            )
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

        self.train_dataset = None
        self.test_dataset = None
        self.vocab = None

    def setup(self):
        """Prepare the datasets."""
        self.train_dataset, self.test_dataset, self.vocab = self.dataset.prepare_data()

    def train_dataloader(self) -> DataLoader:
        """Get training data loader."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers
        )

    def test_dataloader(self) -> DataLoader:
        """Get test data loader."""
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers
        )

    def val_dataloader(self) -> DataLoader:
        """Get validation data loader (same as test for simplicity)."""
        return self.test_dataloader()

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.vocab) if self.vocab else 0

    @property
    def num_classes(self) -> int:
        """Get number of classes."""
        return self.dataset.num_classes

    @property
    def class_names(self) -> List[str]:
        """Get class names."""
        return self.dataset.class_names

class AGNewsDataset:

    """AG News dataset for topic classification."""

    def __init__(
        self,
        data_dir: str = './data/agnews',
        max_vocab_size: int = 25000,
        max_length: int = 128,
        min_freq: int = 2
    ):
        """
        Initialize AG News dataset.

        Args:
            data_dir: Directory to store/load data
            max_vocab_size: Maximum vocabulary size
            max_length: Maximum sequence length
            min_freq: Minimum frequency for vocabulary
        """
        self.data_dir = data_dir
        self.max_vocab_size = max_vocab_size
        self.max_length = max_length
        self.min_freq = min_freq

        self.preprocessor = TextPreprocessor(
            lowercase=True,
            remove_html=True,
            remove_special_chars=True
        )

        self.vocab = None
        self.class_names = ['World', 'Sports', 'Business', 'Sci/Tech']
        self.num_classes = 4

    def load_data(self) -> Tuple[List[str], List[int], List[str], List[int]]:
        """
        Load AG News dataset using HuggingFace datasets.

        Returns:
            train_texts, train_labels, test_texts, test_labels
        """
        try:
            from datasets import load_dataset
            print("Loading AG News dataset from HuggingFace...")

            dataset = load_dataset('ag_news')

            train_texts = [
                f"{t} {d}" for t, d in zip(
                    dataset['train']['text'],
                    dataset['train']['text']
                )
            ]
            train_labels = dataset['train']['label']
            test_texts = [
                f"{t}" for t in dataset['test']['text']
            ]
            test_labels = dataset['test']['label']

            print(f"Loaded {len(train_texts)} training samples and {len(test_texts)} test samples")

            return train_texts, list(train_labels), test_texts, list(test_labels)

        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Generating synthetic data for demonstration...")
            return self._generate_synthetic_data()

    def _generate_synthetic_data(self) -> Tuple[List[str], List[int], List[str], List[int]]:
        """Generate synthetic data for demonstration purposes."""
        templates = {
            0: [
                "United Nations announces new peace initiative in the Middle East.",
                "European leaders gather for climate summit in Brussels.",
                "International trade agreement signed between major economies.",
            ],
            1: [
                "Local team wins championship in exciting final match.",
                "Star athlete breaks world record at international competition.",
                "Major league announces expansion to new cities.",
            ],
            2: [
                "Stock market reaches new highs amid economic optimism.",
                "Tech giant announces quarterly earnings exceed expectations.",
                "Central bank adjusts interest rates to combat inflation.",
            ],
            3: [
                "Scientists discover new breakthrough in renewable energy.",
                "Tech company unveils revolutionary artificial intelligence system.",
                "Space agency announces plans for new Mars mission.",
            ]
        }

        np.random.seed(42)
        train_texts, train_labels = [], []
        test_texts, test_labels = [], []

        for _ in range(2000):
            label = np.random.randint(0, 4)
            train_texts.append(np.random.choice(templates[label]))
            train_labels.append(label)

        for _ in range(400):
            label = np.random.randint(0, 4)
            test_texts.append(np.random.choice(templates[label]))
            test_labels.append(label)

        return train_texts, train_labels, test_texts, test_labels

    def prepare_data(self) -> Tuple[TextClassificationDataset, TextClassificationDataset, Dict]:
        """
        Prepare the dataset for training.

        Returns:
            train_dataset, test_dataset, vocab
        """
        train_texts, train_labels, test_texts, test_labels = self.load_data()

        print("Tokenizing texts...")
        train_tokenized = self.preprocessor.process_batch(train_texts)
        test_tokenized = self.preprocessor.process_batch(test_texts)

        print("Building vocabulary...")
        self.vocab = build_vocabulary(
            train_tokenized,
            max_vocab_size=self.max_vocab_size,
            min_freq=self.min_freq
        )
        print(f"Vocabulary size: {len(self.vocab)}")

        print("Converting to sequences...")
        train_sequences = texts_to_sequences(
            train_tokenized, self.vocab, max_length=self.max_length
        )
        test_sequences = texts_to_sequences(
            test_tokenized, self.vocab, max_length=self.max_length
        )

        train_dataset = TextClassificationDataset(
            train_sequences, train_labels, self.max_length
        )
        test_dataset = TextClassificationDataset(
            test_sequences, test_labels, self.max_length
        )

        return train_dataset, test_dataset, self.vocab
