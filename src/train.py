"""
Training script for text classification models.
"""

import argparse
import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import numpy as np
from typing import Dict, List, Tuple, Optional

# Add parent directory to path
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import TextDataModule
from src.models.lstm_classifier import LSTMClassifier, load_glove_embeddings, download_glove
from src.models.cnn_classifier import CNNClassifier
from src.utils.metrics import compute_metrics, plot_training_history


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 5, min_delta: float = 0.001, mode: str = 'min'):
        """
        Initialize early stopping.

        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
            mode: 'min' for loss, 'max' for accuracy
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score: float) -> bool:
        """Check if training should stop."""
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class Trainer:
    """Trainer class for text classification models."""

    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5
    ):
        """
        Initialize the trainer.

        Args:
            model: PyTorch model to train
            device: Device to train on
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
        """
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=2
        )
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }

    def train_epoch(self, dataloader: DataLoader) -> Tuple[float, float]:
        """
        Train for one epoch.

        Args:
            dataloader: Training data loader

        Returns:
            Tuple of (average loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        progress_bar = tqdm(dataloader, desc='Training', leave=False)

        for batch_idx, (texts, labels) in enumerate(progress_bar):
            texts = texts.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(texts)
            loss = self.criterion(outputs, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })

        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total

        return avg_loss, accuracy

    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """
        Evaluate the model.

        Args:
            dataloader: Evaluation data loader

        Returns:
            Tuple of (average loss, accuracy, predictions, true labels)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for texts, labels in tqdm(dataloader, desc='Evaluating', leave=False):
                texts = texts.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(texts)
                loss = self.criterion(outputs, labels)

                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total

        return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 10,
        early_stopping: Optional[EarlyStopping] = None,
        save_path: Optional[str] = None
    ) -> Dict[str, List[float]]:
        """
        Train the model.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs
            early_stopping: Early stopping callback
            save_path: Path to save the best model

        Returns:
            Training history
        """
        best_val_loss = float('inf')

        for epoch in range(epochs):
            print(f'\nEpoch {epoch + 1}/{epochs}')
            print('-' * 40)

            train_loss, train_acc = self.train_epoch(train_loader)
            val_loss, val_acc, _, _ = self.evaluate(val_loader)

            self.scheduler.step(val_loss)

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)

            print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}%')
            print(f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:.2f}%')

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                if save_path:
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'val_loss': val_loss,
                        'val_acc': val_acc
                    }, save_path)
                    print(f'Model saved to {save_path}')

            if early_stopping and early_stopping(val_loss):
                print(f'Early stopping triggered at epoch {epoch + 1}')
                break

        return self.history


def main():
    parser = argparse.ArgumentParser(description='Train text classification model')
    parser.add_argument('--dataset', type=str, default='imdb',
                        choices=['imdb', 'agnews'],
                        help='Dataset to use')
    parser.add_argument('--model', type=str, default='lstm',
                        choices=['lstm', 'cnn'],
                        help='Model architecture')
    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='LSTM hidden dimension')
    parser.add_argument('--embedding_dim', type=int, default=300,
                        help='Embedding dimension')
    parser.add_argument('--max_vocab_size', type=int, default=25000,
                        help='Maximum vocabulary size')
    parser.add_argument('--max_length', type=int, default=256,
                        help='Maximum sequence length')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout probability')
    parser.add_argument('--use_glove', action='store_true',
                        help='Use GloVe embeddings')
    parser.add_argument('--glove_path', type=str, default=None,
                        help='Path to GloVe embeddings file')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early stopping patience')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Output directory for models and figures')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    print(f'\nLoading {args.dataset} dataset...')
    max_length = args.max_length if args.dataset == 'imdb' else 128

    data_module = TextDataModule(
        dataset_name=args.dataset,
        batch_size=args.batch_size,
        max_vocab_size=args.max_vocab_size,
        max_length=max_length
    )
    data_module.setup()

    train_loader = data_module.train_dataloader()
    val_loader = data_module.val_dataloader()

    print(f'Vocabulary size: {data_module.vocab_size}')
    print(f'Number of classes: {data_module.num_classes}')
    print(f'Class names: {data_module.class_names}')

    pretrained_embeddings = None
    if args.use_glove:
        glove_path = args.glove_path
        if glove_path is None:
            glove_path = download_glove(embedding_dim=args.embedding_dim)

        if glove_path and os.path.exists(glove_path):
            pretrained_embeddings = load_glove_embeddings(
                glove_path, data_module.vocab, args.embedding_dim
            )

    print(f'\nCreating {args.model.upper()} model...')
    if args.model == 'lstm':
        model = LSTMClassifier(
            vocab_size=data_module.vocab_size,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
            num_layers=2,
            num_classes=data_module.num_classes,
            dropout=args.dropout,
            bidirectional=True,
            pretrained_embeddings=pretrained_embeddings
        )
    else:
        model = CNNClassifier(
            vocab_size=data_module.vocab_size,
            embedding_dim=args.embedding_dim,
            num_classes=data_module.num_classes,
            num_filters=100,
            filter_sizes=[3, 4, 5],
            dropout=args.dropout,
            pretrained_embeddings=pretrained_embeddings
        )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')

    trainer = Trainer(model, device, learning_rate=args.lr)
    early_stopping = EarlyStopping(patience=args.patience, mode='min')

    model_save_path = os.path.join(
        args.output_dir, 'models', f'{args.model}_{args.dataset}_best.pt'
    )

    print('\nStarting training...')
    history = trainer.fit(
        train_loader,
        val_loader,
        epochs=args.epochs,
        early_stopping=early_stopping,
        save_path=model_save_path
    )

    history_path = os.path.join(
        args.output_dir, f'{args.model}_{args.dataset}_history.json'
    )
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    with open(history_path, 'w') as f:
        json.dump(history, f)
    print(f'\nTraining history saved to {history_path}')

    figure_path = os.path.join(
        args.output_dir, 'figures', f'{args.model}_{args.dataset}_training.png'
    )
    plot_training_history(history, save_path=figure_path)
    print(f'Training curves saved to {figure_path}')

    print('\nFinal Evaluation:')
    val_loss, val_acc, y_pred, y_true = trainer.evaluate(val_loader)
    metrics = compute_metrics(y_true, y_pred)

    print(f'Accuracy: {metrics["accuracy"] * 100:.2f}%')
    print(f'Precision: {metrics["precision"] * 100:.2f}%')
    print(f'Recall: {metrics["recall"] * 100:.2f}%')
    print(f'F1 Score: {metrics["f1"] * 100:.2f}%')

    metrics_path = os.path.join(
        args.output_dir, f'{args.model}_{args.dataset}_metrics.json'
    )
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f'\nMetrics saved to {metrics_path}')


if __name__ == '__main__':
    main()
