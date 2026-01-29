"""
Evaluation script for text classification models.
"""

import argparse
import os
import json
import torch
import numpy as np
from typing import Dict, List

# Add parent directory to path
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import TextDataModule
from src.models.lstm_classifier import LSTMClassifier
from src.models.cnn_classifier import CNNClassifier
from src.utils.metrics import (
    compute_metrics,
    get_classification_report,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_class_distribution
)


def load_model(
    model_path: str,
    model_type: str,
    vocab_size: int,
    num_classes: int,
    embedding_dim: int = 300,
    hidden_dim: int = 256,
    device: torch.device = None
) -> torch.nn.Module:
    """
    Load a trained model from checkpoint.

    Args:
        model_path: Path to model checkpoint
        model_type: Model type ('lstm' or 'cnn')
        vocab_size: Vocabulary size
        num_classes: Number of classes
        embedding_dim: Embedding dimension
        hidden_dim: Hidden dimension (for LSTM)
        device: Device to load model on

    Returns:
        Loaded model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if model_type == 'lstm':
        model = LSTMClassifier(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=2,
            num_classes=num_classes,
            dropout=0.5,
            bidirectional=True
        )
    else:
        model = CNNClassifier(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            num_filters=100,
            filter_sizes=[3, 4, 5],
            dropout=0.5
        )

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device
) -> Dict:
    """
    Evaluate a model on a dataset.

    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device

    Returns:
        Dictionary with predictions and labels
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for texts, labels in dataloader:
            texts = texts.to(device)
            outputs = model(texts)
            _, predicted = torch.max(outputs.data, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    return {
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels)
    }
