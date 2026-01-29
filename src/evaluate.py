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


def main():
    parser = argparse.ArgumentParser(description='Evaluate text classification model')
    parser.add_argument('--dataset', type=str, default='imdb',
                        choices=['imdb', 'agnews'],
                        help='Dataset to evaluate on')
    parser.add_argument('--model', type=str, default='lstm',
                        choices=['lstm', 'cnn'],
                        help='Model architecture')
    parser.add_argument('--model_path', type=str, default=None,
                        help='Path to trained model checkpoint')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size')
    parser.add_argument('--max_vocab_size', type=int, default=25000,
                        help='Maximum vocabulary size')
    parser.add_argument('--max_length', type=int, default=256,
                        help='Maximum sequence length')
    parser.add_argument('--embedding_dim', type=int, default=300,
                        help='Embedding dimension')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='LSTM hidden dimension')
    parser.add_argument('--output_dir', type=str, default='./results',
                        help='Output directory for results')
    parser.add_argument('--compare', action='store_true',
                        help='Compare multiple models')

    args = parser.parse_args()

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

    test_loader = data_module.test_dataloader()
    class_names = data_module.class_names

    print(f'Vocabulary size: {data_module.vocab_size}')
    print(f'Number of classes: {data_module.num_classes}')
    print(f'Class names: {class_names}')

    os.makedirs(os.path.join(args.output_dir, 'figures'), exist_ok=True)

    if args.compare:
        print('\nComparing models...')
        results = {}

        for model_type in ['lstm', 'cnn']:
            model_path = os.path.join(
                args.output_dir, 'models', f'{model_type}_{args.dataset}_best.pt'
            )

            if not os.path.exists(model_path):
                print(f'Model not found: {model_path}, skipping...')
                continue

            print(f'\nEvaluating {model_type.upper()} model...')

            model = load_model(
                model_path,
                model_type,
                data_module.vocab_size,
                data_module.num_classes,
                args.embedding_dim,
                args.hidden_dim,
                device
            )

            eval_results = evaluate_model(model, test_loader, device)
            metrics = compute_metrics(
                eval_results['labels'],
                eval_results['predictions']
            )

            results[model_type.upper()] = metrics

            print(f'{model_type.upper()} Results:')
            print(f'  Accuracy: {metrics["accuracy"] * 100:.2f}%')
            print(f'  Precision: {metrics["precision"] * 100:.2f}%')
            print(f'  Recall: {metrics["recall"] * 100:.2f}%')
            print(f'  F1 Score: {metrics["f1"] * 100:.2f}%')

            cm_path = os.path.join(
                args.output_dir, 'figures',
                f'{model_type}_{args.dataset}_confusion_matrix.png'
            )
            plot_confusion_matrix(
                eval_results['labels'],
                eval_results['predictions'],
                class_names=class_names,
                save_path=cm_path,
                title=f'{model_type.upper()} Confusion Matrix ({args.dataset})'
            )
            print(f'  Confusion matrix saved to {cm_path}')

        if len(results) > 1:
            comparison_path = os.path.join(
                args.output_dir, 'figures',
                f'model_comparison_{args.dataset}.png'
            )
            plot_model_comparison(results, save_path=comparison_path)
            print(f'\nModel comparison saved to {comparison_path}')

        comparison_results_path = os.path.join(
            args.output_dir, f'comparison_{args.dataset}.json'
        )
        with open(comparison_results_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'Comparison results saved to {comparison_results_path}')

    else:
        if args.model_path is None:
            args.model_path = os.path.join(
                args.output_dir, 'models', f'{args.model}_{args.dataset}_best.pt'
            )

        if not os.path.exists(args.model_path):
            print(f'Model not found: {args.model_path}')
            print('Please train the model first using train.py')
            return

        print(f'\nLoading model from {args.model_path}...')

        model = load_model(
            args.model_path,
            args.model,
            data_module.vocab_size,
            data_module.num_classes,
            args.embedding_dim,
            args.hidden_dim,
            device
        )

        print('\nEvaluating...')
        eval_results = evaluate_model(model, test_loader, device)

        metrics = compute_metrics(
            eval_results['labels'],
            eval_results['predictions']
        )

        print('\nResults:')
        print(f'Accuracy: {metrics["accuracy"] * 100:.2f}%')
        print(f'Precision: {metrics["precision"] * 100:.2f}%')
        print(f'Recall: {metrics["recall"] * 100:.2f}%')
        print(f'F1 Score: {metrics["f1"] * 100:.2f}%')

        print('\nClassification Report:')
        report = get_classification_report(
            eval_results['labels'],
            eval_results['predictions'],
            target_names=class_names
        )
        print(report)

        cm_path = os.path.join(
            args.output_dir, 'figures',
            f'{args.model}_{args.dataset}_confusion_matrix.png'
        )
        plot_confusion_matrix(
            eval_results['labels'],
            eval_results['predictions'],
            class_names=class_names,
            save_path=cm_path,
            title=f'{args.model.upper()} Confusion Matrix ({args.dataset})'
        )
        print(f'\nConfusion matrix saved to {cm_path}')

        dist_path = os.path.join(
            args.output_dir, 'figures',
            f'{args.dataset}_class_distribution.png'
        )
        plot_class_distribution(
            eval_results['labels'],
            class_names=class_names,
            save_path=dist_path,
            title=f'{args.dataset} Test Set Class Distribution'
        )
        print(f'Class distribution saved to {dist_path}')

        metrics_path = os.path.join(
            args.output_dir, f'{args.model}_{args.dataset}_eval_metrics.json'
        )
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f'Metrics saved to {metrics_path}')


if __name__ == '__main__':
    main()
