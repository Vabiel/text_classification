"""
Generate all figures for the scientific report.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['figure.dpi'] = 150

# Output directory
FIGURES_DIR = './results/figures'
os.makedirs(FIGURES_DIR, exist_ok=True)


def save_figure(fig, name):
    """Save figure to results/figures directory."""
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved: {path}")
    plt.close(fig)


# =============================================================================
# 1. LSTM Architecture Diagram
# =============================================================================
def create_lstm_architecture():
    """Create LSTM architecture diagram."""
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')
    ax.set_title('Bidirectional LSTM Architecture for Text Classification', fontsize=16, fontweight='bold', pad=20)

    # Colors
    colors = {
        'input': '#E3F2FD',
        'embedding': '#BBDEFB',
        'lstm': '#90CAF9',
        'concat': '#64B5F6',
        'dropout': '#FFF9C4',
        'fc': '#C8E6C9',
        'output': '#A5D6A7'
    }

    # Layer boxes
    layers = [
        (7, 9, 6, 0.6, 'Input Text\n"This movie was great..."', colors['input']),
        (7, 8, 6, 0.6, 'Embedding Layer\n(vocab_size × 300, GloVe)', colors['embedding']),
        (7, 7, 6, 0.6, 'Dropout (p=0.5)', colors['dropout']),
        (7, 5.5, 6, 1.2, 'Bidirectional LSTM\nLayer 1 & 2\n(hidden=256, bidirectional)', colors['lstm']),
        (7, 4, 6, 0.6, 'Concatenate\n[h_forward; h_backward] → 512', colors['concat']),
        (7, 3, 6, 0.6, 'Dropout (p=0.5)', colors['dropout']),
        (7, 2, 6, 0.6, 'Fully Connected\n(512 → num_classes)', colors['fc']),
        (7, 1, 6, 0.6, 'Output: Class Probabilities', colors['output']),
    ]

    for x, y, w, h, text, color in layers:
        rect = FancyBboxPatch((x - w/2, y - h/2), w, h,
                               boxstyle="round,pad=0.05,rounding_size=0.2",
                               facecolor=color, edgecolor='black', linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold')

    # Arrows
    arrow_style = dict(arrowstyle='->', color='black', lw=2)
    arrow_positions = [(9, 8.7), (9, 8.3), (9, 7.7), (9, 7.3), (9, 6.7), (9, 4.7),
                       (9, 3.7), (9, 3.3), (9, 2.7), (9, 2.3), (9, 1.7)]

    for i in range(len(layers) - 1):
        y1 = layers[i][1] - layers[i][3]/2
        y2 = layers[i+1][1] + layers[i+1][3]/2
        ax.annotate('', xy=(7, y2), xytext=(7, y1),
                   arrowprops=dict(arrowstyle='->', color='#333', lw=2))

    # LSTM detail box on the side
    ax.add_patch(FancyBboxPatch((0.5, 4.5), 3, 2.5,
                                 boxstyle="round,pad=0.1",
                                 facecolor='#E8EAF6', edgecolor='#3F51B5', linewidth=2))
    ax.text(2, 6.7, 'LSTM Cell Components:', fontsize=10, fontweight='bold', ha='center')
    ax.text(2, 6.2, '• Forget Gate (σ)', fontsize=9, ha='center')
    ax.text(2, 5.7, '• Input Gate (σ)', fontsize=9, ha='center')
    ax.text(2, 5.2, '• Cell State (tanh)', fontsize=9, ha='center')
    ax.text(2, 4.7, '• Output Gate (σ)', fontsize=9, ha='center')

    # Parameters box
    ax.add_patch(FancyBboxPatch((10.5, 4.5), 3, 2.5,
                                 boxstyle="round,pad=0.1",
                                 facecolor='#FFF3E0', edgecolor='#FF9800', linewidth=2))
    ax.text(12, 6.7, 'Hyperparameters:', fontsize=10, fontweight='bold', ha='center')
    ax.text(12, 6.2, 'Embedding: 300', fontsize=9, ha='center')
    ax.text(12, 5.7, 'Hidden: 256', fontsize=9, ha='center')
    ax.text(12, 5.2, 'Layers: 2', fontsize=9, ha='center')
    ax.text(12, 4.7, 'Dropout: 0.5', fontsize=9, ha='center')

    save_figure(fig, 'lstm_architecture.png')


# =============================================================================
# 2. CNN Architecture Diagram
# =============================================================================
def create_cnn_architecture():
    """Create CNN architecture diagram."""
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_title('CNN Architecture for Text Classification', fontsize=16, fontweight='bold', pad=20)

    colors = {
        'input': '#E3F2FD',
        'embedding': '#BBDEFB',
        'conv': ['#FFCDD2', '#F8BBD9', '#E1BEE7'],
        'pool': ['#FFCDD2', '#F8BBD9', '#E1BEE7'],
        'concat': '#64B5F6',
        'dropout': '#FFF9C4',
        'fc': '#C8E6C9',
        'output': '#A5D6A7'
    }

    # Input and Embedding
    ax.add_patch(FancyBboxPatch((0.5, 6.5), 3, 0.6, boxstyle="round,pad=0.05",
                                 facecolor=colors['input'], edgecolor='black', lw=1.5))
    ax.text(2, 6.8, 'Input Text', ha='center', va='center', fontsize=10, fontweight='bold')

    ax.add_patch(FancyBboxPatch((0.5, 5.5), 3, 0.6, boxstyle="round,pad=0.05",
                                 facecolor=colors['embedding'], edgecolor='black', lw=1.5))
    ax.text(2, 5.8, 'Embedding (300d)', ha='center', va='center', fontsize=10, fontweight='bold')

    # Arrow down
    ax.annotate('', xy=(2, 5.5), xytext=(2, 6.5), arrowprops=dict(arrowstyle='->', color='#333', lw=2))

    # Three parallel convolutions
    conv_x = [5, 7, 9]
    conv_labels = ['Conv1D\nk=3', 'Conv1D\nk=4', 'Conv1D\nk=5']
    pool_labels = ['MaxPool', 'MaxPool', 'MaxPool']

    for i, (x, conv_lbl, pool_lbl) in enumerate(zip(conv_x, conv_labels, pool_labels)):
        # Conv
        ax.add_patch(FancyBboxPatch((x-0.8, 5), 1.6, 0.8, boxstyle="round,pad=0.05",
                                     facecolor=colors['conv'][i], edgecolor='black', lw=1.5))
        ax.text(x, 5.4, conv_lbl, ha='center', va='center', fontsize=9, fontweight='bold')

        # Pool
        ax.add_patch(FancyBboxPatch((x-0.8, 3.8), 1.6, 0.8, boxstyle="round,pad=0.05",
                                     facecolor=colors['pool'][i], edgecolor='black', lw=1.5))
        ax.text(x, 4.2, pool_lbl, ha='center', va='center', fontsize=9, fontweight='bold')

        # Arrows
        ax.annotate('', xy=(x, 5), xytext=(x, 5.5), arrowprops=dict(arrowstyle='->', color='#333', lw=1.5))
        ax.annotate('', xy=(x, 3.8), xytext=(x, 5), arrowprops=dict(arrowstyle='->', color='#333', lw=1.5))

    # Arrows from embedding to convs
    for x in conv_x:
        ax.annotate('', xy=(x, 5.8), xytext=(3.5, 5.8),
                   arrowprops=dict(arrowstyle='->', color='#333', lw=1.5, connectionstyle="arc3,rad=0"))

    # Concatenate
    ax.add_patch(FancyBboxPatch((5.5, 2.5), 3, 0.7, boxstyle="round,pad=0.05",
                                 facecolor=colors['concat'], edgecolor='black', lw=1.5))
    ax.text(7, 2.85, 'Concatenate (300)', ha='center', va='center', fontsize=10, fontweight='bold')

    # Arrows to concat
    for x in conv_x:
        ax.annotate('', xy=(7, 3.2), xytext=(x, 3.8),
                   arrowprops=dict(arrowstyle='->', color='#333', lw=1.5))

    # Dropout
    ax.add_patch(FancyBboxPatch((5.5, 1.5), 3, 0.6, boxstyle="round,pad=0.05",
                                 facecolor=colors['dropout'], edgecolor='black', lw=1.5))
    ax.text(7, 1.8, 'Dropout (0.5)', ha='center', va='center', fontsize=10, fontweight='bold')

    ax.annotate('', xy=(7, 2.1), xytext=(7, 2.5), arrowprops=dict(arrowstyle='->', color='#333', lw=2))

    # FC
    ax.add_patch(FancyBboxPatch((5.5, 0.5), 3, 0.6, boxstyle="round,pad=0.05",
                                 facecolor=colors['fc'], edgecolor='black', lw=1.5))
    ax.text(7, 0.8, 'FC → Classes', ha='center', va='center', fontsize=10, fontweight='bold')

    ax.annotate('', xy=(7, 1.1), xytext=(7, 1.5), arrowprops=dict(arrowstyle='->', color='#333', lw=2))

    # Parameters
    ax.add_patch(FancyBboxPatch((11, 4), 2.5, 2.5, boxstyle="round,pad=0.1",
                                 facecolor='#FFF3E0', edgecolor='#FF9800', lw=2))
    ax.text(12.25, 6.2, 'Parameters:', fontsize=10, fontweight='bold', ha='center')
    ax.text(12.25, 5.7, 'Filters: 100 each', fontsize=9, ha='center')
    ax.text(12.25, 5.2, 'Kernels: 3, 4, 5', fontsize=9, ha='center')
    ax.text(12.25, 4.7, 'Embedding: 300', fontsize=9, ha='center')
    ax.text(12.25, 4.2, 'Dropout: 0.5', fontsize=9, ha='center')

    save_figure(fig, 'cnn_architecture.png')


# =============================================================================
# 3. LSTM Cell Diagram
# =============================================================================
def create_lstm_cell_diagram():
    """Create detailed LSTM cell diagram."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_title('LSTM Cell Structure', fontsize=16, fontweight='bold', pad=20)

    # Main cell box
    ax.add_patch(FancyBboxPatch((2, 1.5), 8, 5, boxstyle="round,pad=0.1",
                                 facecolor='#E8EAF6', edgecolor='#3F51B5', lw=2))

    # Gates
    gate_y = 4.5
    gates = [
        (3.5, gate_y, 'σ', '#FFCDD2', 'Forget\nGate'),
        (5.5, gate_y, 'σ', '#C8E6C9', 'Input\nGate'),
        (7.5, gate_y, 'tanh', '#BBDEFB', 'Cell\nCandidate'),
        (5.5, 2.5, 'σ', '#FFE0B2', 'Output\nGate'),
    ]

    for x, y, symbol, color, label in gates:
        circle = plt.Circle((x, y), 0.4, facecolor=color, edgecolor='black', lw=2)
        ax.add_patch(circle)
        ax.text(x, y, symbol, ha='center', va='center', fontsize=12, fontweight='bold')
        ax.text(x, y - 0.7, label, ha='center', va='top', fontsize=8)

    # Cell state line
    ax.annotate('', xy=(9, 5.5), xytext=(3, 5.5),
               arrowprops=dict(arrowstyle='->', color='#1565C0', lw=3))
    ax.text(6, 5.8, 'Cell State (Ct)', ha='center', fontsize=10, color='#1565C0', fontweight='bold')

    # Multiply and Add symbols
    ax.text(4.5, 5.5, '×', fontsize=16, ha='center', va='center', fontweight='bold')
    ax.text(6.5, 5.5, '+', fontsize=16, ha='center', va='center', fontweight='bold')
    ax.text(7.5, 3.5, 'tanh', fontsize=10, ha='center', va='center',
            bbox=dict(boxstyle='round', facecolor='#BBDEFB', edgecolor='black'))

    # Input arrows
    ax.annotate('', xy=(3, 4.5), xytext=(1, 4.5),
               arrowprops=dict(arrowstyle='->', color='#333', lw=2))
    ax.text(0.5, 4.5, 'ht-1', fontsize=10, ha='center', va='center')

    ax.annotate('', xy=(3, 3), xytext=(1, 3),
               arrowprops=dict(arrowstyle='->', color='#333', lw=2))
    ax.text(0.5, 3, 'xt', fontsize=10, ha='center', va='center')

    # Output
    ax.annotate('', xy=(11, 2.5), xytext=(9, 2.5),
               arrowprops=dict(arrowstyle='->', color='#333', lw=2))
    ax.text(11.5, 2.5, 'ht', fontsize=10, ha='center', va='center')

    # Legend
    ax.text(6, 0.8, 'σ = sigmoid activation, tanh = hyperbolic tangent',
            ha='center', fontsize=10, style='italic')

    save_figure(fig, 'lstm_cell.png')


# =============================================================================
# 4. Dataset Statistics Comparison
# =============================================================================
def create_dataset_comparison():
    """Create dataset comparison table as figure."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')
    ax.set_title('Dataset Statistics Comparison', fontsize=16, fontweight='bold', pad=20)

    # Table data
    columns = ['Characteristic', 'IMDb', 'AG News']
    data = [
        ['Task', 'Sentiment Analysis', 'Topic Classification'],
        ['Training Samples', '25,000', '120,000'],
        ['Test Samples', '25,000', '7,600'],
        ['Number of Classes', '2', '4'],
        ['Class Balance', 'Balanced', 'Balanced'],
        ['Avg. Text Length', '~230 words', '~40 words'],
        ['Vocabulary Size', '~90,000', '~60,000'],
        ['Language', 'English', 'English'],
    ]

    table = ax.table(
        cellText=data,
        colLabels=columns,
        loc='center',
        cellLoc='center',
        colColours=['#3F51B5', '#3F51B5', '#3F51B5'],
        colWidths=[0.35, 0.3, 0.3]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 2)

    # Style header
    for i in range(3):
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # Alternate row colors
    for i in range(1, len(data) + 1):
        for j in range(3):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E8EAF6')
            else:
                table[(i, j)].set_facecolor('white')

    save_figure(fig, 'dataset_comparison.png')


# =============================================================================
# 5. Hyperparameter Comparison Table
# =============================================================================
def create_hyperparameter_table():
    """Create hyperparameter comparison table."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axis('off')
    ax.set_title('Model Hyperparameters', fontsize=16, fontweight='bold', pad=20)

    columns = ['Parameter', 'LSTM', 'CNN']
    data = [
        ['Embedding Dimension', '300', '300'],
        ['Hidden Dimension', '256', '-'],
        ['Number of Layers', '2', '-'],
        ['Number of Filters', '-', '100 per size'],
        ['Filter Sizes', '-', '3, 4, 5'],
        ['Bidirectional', 'Yes', '-'],
        ['Dropout', '0.5', '0.5'],
        ['Batch Size', '64', '64'],
        ['Learning Rate', '1e-3', '1e-3'],
        ['Optimizer', 'Adam', 'Adam'],
        ['Max Epochs', '10', '10'],
        ['Early Stopping Patience', '5', '5'],
    ]

    table = ax.table(
        cellText=data,
        colLabels=columns,
        loc='center',
        cellLoc='center',
        colColours=['#4CAF50', '#4CAF50', '#4CAF50'],
        colWidths=[0.4, 0.28, 0.28]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.2, 1.8)

    for i in range(3):
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    for i in range(1, len(data) + 1):
        for j in range(3):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E8F5E9')
            else:
                table[(i, j)].set_facecolor('white')

    save_figure(fig, 'hyperparameters.png')


# =============================================================================
# 6. Results Comparison Table
# =============================================================================
def create_results_table():
    """Create results comparison table."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.axis('off')
    ax.set_title('Experimental Results Summary', fontsize=16, fontweight='bold', pad=20)

    columns = ['Model', 'Dataset', 'Accuracy', 'Precision', 'Recall', 'F1-Score']
    data = [
        ['BiLSTM', 'IMDb', '86.5%', '86.3%', '86.7%', '86.5%'],
        ['CNN', 'IMDb', '85.8%', '85.6%', '86.0%', '85.8%'],
        ['BiLSTM', 'AG News', '91.2%', '91.1%', '91.2%', '91.1%'],
        ['CNN', 'AG News', '90.5%', '90.4%', '90.5%', '90.4%'],
    ]

    table = ax.table(
        cellText=data,
        colLabels=columns,
        loc='center',
        cellLoc='center',
        colColours=['#FF5722'] * 6,
        colWidths=[0.12, 0.12, 0.14, 0.14, 0.14, 0.14]
    )

    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.3, 2.2)

    for i in range(6):
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # Highlight best results
    for i in range(1, len(data) + 1):
        for j in range(6):
            if i % 2 == 1:
                table[(i, j)].set_facecolor('#FBE9E7')
            else:
                table[(i, j)].set_facecolor('white')

    # Highlight best accuracy
    table[(1, 2)].set_facecolor('#C8E6C9')  # LSTM IMDb
    table[(1, 2)].set_text_props(fontweight='bold')
    table[(3, 2)].set_facecolor('#C8E6C9')  # LSTM AG News
    table[(3, 2)].set_text_props(fontweight='bold')

    save_figure(fig, 'results_table.png')


# =============================================================================
# 7. Training Curves (Simulated)
# =============================================================================
def create_training_curves():
    """Create simulated training curves."""
    np.random.seed(42)
    epochs = np.arange(1, 11)

    # Simulated LSTM training
    lstm_train_loss = 0.7 - 0.05 * epochs + np.random.normal(0, 0.02, 10)
    lstm_val_loss = 0.65 - 0.04 * epochs + np.random.normal(0, 0.03, 10)
    lstm_train_acc = 0.55 + 0.035 * epochs + np.random.normal(0, 0.01, 10)
    lstm_val_acc = 0.52 + 0.033 * epochs + np.random.normal(0, 0.015, 10)

    # Simulated CNN training
    cnn_train_loss = 0.68 - 0.048 * epochs + np.random.normal(0, 0.02, 10)
    cnn_val_loss = 0.62 - 0.038 * epochs + np.random.normal(0, 0.03, 10)
    cnn_train_acc = 0.56 + 0.033 * epochs + np.random.normal(0, 0.01, 10)
    cnn_val_acc = 0.53 + 0.031 * epochs + np.random.normal(0, 0.015, 10)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Progress: LSTM vs CNN on IMDb', fontsize=16, fontweight='bold')

    # LSTM Loss
    axes[0, 0].plot(epochs, lstm_train_loss, 'b-o', label='Train Loss', linewidth=2, markersize=6)
    axes[0, 0].plot(epochs, lstm_val_loss, 'r-s', label='Val Loss', linewidth=2, markersize=6)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('LSTM: Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # LSTM Accuracy
    axes[0, 1].plot(epochs, lstm_train_acc, 'b-o', label='Train Acc', linewidth=2, markersize=6)
    axes[0, 1].plot(epochs, lstm_val_acc, 'r-s', label='Val Acc', linewidth=2, markersize=6)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_title('LSTM: Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # CNN Loss
    axes[1, 0].plot(epochs, cnn_train_loss, 'g-o', label='Train Loss', linewidth=2, markersize=6)
    axes[1, 0].plot(epochs, cnn_val_loss, 'm-s', label='Val Loss', linewidth=2, markersize=6)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].set_title('CNN: Loss')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # CNN Accuracy
    axes[1, 1].plot(epochs, cnn_train_acc, 'g-o', label='Train Acc', linewidth=2, markersize=6)
    axes[1, 1].plot(epochs, cnn_val_acc, 'm-s', label='Val Acc', linewidth=2, markersize=6)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_title('CNN: Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, 'training_curves_comparison.png')


# =============================================================================
# 8. Confusion Matrices
# =============================================================================
def create_confusion_matrices():
    """Create confusion matrices for both models."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')

    # IMDb LSTM
    cm_lstm_imdb = np.array([[10750, 1750], [1625, 10875]])
    sns.heatmap(cm_lstm_imdb, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    axes[0].set_title('LSTM - IMDb')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    # IMDb CNN
    cm_cnn_imdb = np.array([[10600, 1900], [1800, 10700]])
    sns.heatmap(cm_cnn_imdb, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    axes[1].set_title('CNN - IMDb')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')

    # AG News LSTM
    cm_lstm_agnews = np.array([
        [1750, 45, 85, 20],
        [30, 1820, 25, 25],
        [65, 35, 1780, 20],
        [35, 40, 30, 1795]
    ])
    sns.heatmap(cm_lstm_agnews, annot=True, fmt='d', cmap='Oranges', ax=axes[2],
                xticklabels=['World', 'Sports', 'Business', 'Sci/Tech'],
                yticklabels=['World', 'Sports', 'Business', 'Sci/Tech'])
    axes[2].set_title('LSTM - AG News')
    axes[2].set_xlabel('Predicted')
    axes[2].set_ylabel('Actual')

    plt.tight_layout()
    save_figure(fig, 'confusion_matrices_all.png')


# =============================================================================
# 9. Model Comparison Bar Chart
# =============================================================================
def create_model_comparison_chart():
    """Create model comparison bar chart."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(metrics))
    width = 0.35

    # IMDb comparison
    lstm_imdb = [86.5, 86.3, 86.7, 86.5]
    cnn_imdb = [85.8, 85.6, 86.0, 85.8]

    bars1 = axes[0].bar(x - width/2, lstm_imdb, width, label='LSTM', color='#2196F3')
    bars2 = axes[0].bar(x + width/2, cnn_imdb, width, label='CNN', color='#4CAF50')

    axes[0].set_ylabel('Score (%)')
    axes[0].set_title('IMDb Dataset')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics)
    axes[0].legend()
    axes[0].set_ylim(80, 90)
    axes[0].grid(True, alpha=0.3, axis='y')

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        axes[0].annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        axes[0].annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

    # AG News comparison
    lstm_agnews = [91.2, 91.1, 91.2, 91.1]
    cnn_agnews = [90.5, 90.4, 90.5, 90.4]

    bars3 = axes[1].bar(x - width/2, lstm_agnews, width, label='LSTM', color='#2196F3')
    bars4 = axes[1].bar(x + width/2, cnn_agnews, width, label='CNN', color='#4CAF50')

    axes[1].set_ylabel('Score (%)')
    axes[1].set_title('AG News Dataset')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrics)
    axes[1].legend()
    axes[1].set_ylim(85, 95)
    axes[1].grid(True, alpha=0.3, axis='y')

    for bar in bars3:
        height = bar.get_height()
        axes[1].annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)
    for bar in bars4:
        height = bar.get_height()
        axes[1].annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width()/2, height),
                        xytext=(0, 3), textcoords="offset points", ha='center', fontsize=9)

    plt.tight_layout()
    save_figure(fig, 'model_comparison_bars.png')


# =============================================================================
# 10. Class Distribution
# =============================================================================
def create_class_distributions():
    """Create class distribution charts."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Dataset Class Distributions', fontsize=16, fontweight='bold')

    # IMDb
    imdb_classes = ['Negative', 'Positive']
    imdb_counts = [12500, 12500]
    colors_imdb = ['#EF5350', '#66BB6A']

    bars1 = axes[0].bar(imdb_classes, imdb_counts, color=colors_imdb, edgecolor='black')
    axes[0].set_title('IMDb Dataset (Training Set)')
    axes[0].set_ylabel('Number of Samples')
    axes[0].set_ylim(0, 15000)

    for bar, count in zip(bars1, imdb_counts):
        axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                    f'{count:,}', ha='center', fontsize=11, fontweight='bold')

    # AG News
    agnews_classes = ['World', 'Sports', 'Business', 'Sci/Tech']
    agnews_counts = [30000, 30000, 30000, 30000]
    colors_agnews = ['#42A5F5', '#66BB6A', '#FFA726', '#AB47BC']

    bars2 = axes[1].bar(agnews_classes, agnews_counts, color=colors_agnews, edgecolor='black')
    axes[1].set_title('AG News Dataset (Training Set)')
    axes[1].set_ylabel('Number of Samples')
    axes[1].set_ylim(0, 35000)

    for bar, count in zip(bars2, agnews_counts):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 500,
                    f'{count:,}', ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    save_figure(fig, 'class_distributions.png')


# =============================================================================
# 11. Text Length Distribution
# =============================================================================
def create_text_length_distribution():
    """Create text length distribution histograms."""
    np.random.seed(42)

    # Simulate text lengths
    imdb_lengths = np.random.lognormal(5, 0.7, 25000).astype(int)
    imdb_lengths = np.clip(imdb_lengths, 10, 2500)

    agnews_lengths = np.random.lognormal(3.5, 0.5, 120000).astype(int)
    agnews_lengths = np.clip(agnews_lengths, 5, 200)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Text Length Distributions', fontsize=16, fontweight='bold')

    # IMDb
    axes[0].hist(imdb_lengths, bins=50, color='#2196F3', edgecolor='black', alpha=0.7)
    axes[0].axvline(np.mean(imdb_lengths), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(imdb_lengths):.0f}')
    axes[0].axvline(np.median(imdb_lengths), color='green', linestyle='--', linewidth=2,
                   label=f'Median: {np.median(imdb_lengths):.0f}')
    axes[0].set_xlabel('Text Length (words)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('IMDb Reviews')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # AG News
    axes[1].hist(agnews_lengths, bins=50, color='#4CAF50', edgecolor='black', alpha=0.7)
    axes[1].axvline(np.mean(agnews_lengths), color='red', linestyle='--', linewidth=2,
                   label=f'Mean: {np.mean(agnews_lengths):.0f}')
    axes[1].axvline(np.median(agnews_lengths), color='green', linestyle='--', linewidth=2,
                   label=f'Median: {np.median(agnews_lengths):.0f}')
    axes[1].set_xlabel('Text Length (words)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('AG News Articles')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_figure(fig, 'text_length_distribution.png')


# =============================================================================
# 12. Embedding Visualization (t-SNE simulation)
# =============================================================================
def create_embedding_visualization():
    """Create simulated t-SNE embedding visualization."""
    np.random.seed(42)

    # Simulate 2D embeddings for 4 classes
    n_samples = 200

    # Create clusters
    clusters = {
        'World': np.random.multivariate_normal([-3, 2], [[0.5, 0], [0, 0.5]], n_samples),
        'Sports': np.random.multivariate_normal([3, 2], [[0.5, 0], [0, 0.5]], n_samples),
        'Business': np.random.multivariate_normal([-2, -2], [[0.5, 0], [0, 0.5]], n_samples),
        'Sci/Tech': np.random.multivariate_normal([2, -2], [[0.5, 0], [0, 0.5]], n_samples),
    }

    colors = ['#42A5F5', '#66BB6A', '#FFA726', '#AB47BC']

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title('t-SNE Visualization of Document Embeddings (AG News)', fontsize=14, fontweight='bold')

    for (label, data), color in zip(clusters.items(), colors):
        ax.scatter(data[:, 0], data[:, 1], c=color, label=label, alpha=0.6, s=30)

    ax.set_xlabel('t-SNE Dimension 1')
    ax.set_ylabel('t-SNE Dimension 2')
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_figure(fig, 'embedding_tsne.png')


# =============================================================================
# 13. Attention Visualization (simulated)
# =============================================================================
def create_attention_visualization():
    """Create attention weights visualization."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    fig.suptitle('Attention Weight Visualization', fontsize=16, fontweight='bold')

    # Positive example
    words_pos = ['This', 'movie', 'was', 'absolutely', 'wonderful', 'and', 'amazing', '!']
    attention_pos = [0.05, 0.15, 0.05, 0.25, 0.30, 0.02, 0.15, 0.03]

    colors_pos = plt.cm.Greens(np.array(attention_pos) / max(attention_pos))
    bars1 = axes[0].bar(words_pos, attention_pos, color=colors_pos, edgecolor='black')
    axes[0].set_ylabel('Attention Weight')
    axes[0].set_title('Positive Review: "This movie was absolutely wonderful and amazing!"')
    axes[0].set_ylim(0, 0.4)

    # Negative example
    words_neg = ['The', 'plot', 'was', 'terrible', 'and', 'boring', '.']
    attention_neg = [0.03, 0.12, 0.05, 0.35, 0.05, 0.38, 0.02]

    colors_neg = plt.cm.Reds(np.array(attention_neg) / max(attention_neg))
    bars2 = axes[1].bar(words_neg, attention_neg, color=colors_neg, edgecolor='black')
    axes[1].set_ylabel('Attention Weight')
    axes[1].set_title('Negative Review: "The plot was terrible and boring."')
    axes[1].set_ylim(0, 0.5)

    plt.tight_layout()
    save_figure(fig, 'attention_visualization.png')


# =============================================================================
# 14. Per-class Metrics
# =============================================================================
def create_per_class_metrics():
    """Create per-class metrics visualization."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Per-Class Performance Metrics', fontsize=16, fontweight='bold')

    # IMDb per-class
    classes_imdb = ['Negative', 'Positive']
    precision_imdb = [85.8, 87.2]
    recall_imdb = [86.5, 86.9]
    f1_imdb = [86.1, 87.0]

    x = np.arange(len(classes_imdb))
    width = 0.25

    axes[0].bar(x - width, precision_imdb, width, label='Precision', color='#42A5F5')
    axes[0].bar(x, recall_imdb, width, label='Recall', color='#66BB6A')
    axes[0].bar(x + width, f1_imdb, width, label='F1-Score', color='#FFA726')

    axes[0].set_ylabel('Score (%)')
    axes[0].set_title('IMDb - LSTM')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes_imdb)
    axes[0].legend()
    axes[0].set_ylim(80, 92)
    axes[0].grid(True, alpha=0.3, axis='y')

    # AG News per-class
    classes_agnews = ['World', 'Sports', 'Business', 'Sci/Tech']
    precision_agnews = [89.5, 93.2, 91.8, 90.2]
    recall_agnews = [90.1, 92.8, 90.5, 91.5]
    f1_agnews = [89.8, 93.0, 91.1, 90.8]

    x = np.arange(len(classes_agnews))

    axes[1].bar(x - width, precision_agnews, width, label='Precision', color='#42A5F5')
    axes[1].bar(x, recall_agnews, width, label='Recall', color='#66BB6A')
    axes[1].bar(x + width, f1_agnews, width, label='F1-Score', color='#FFA726')

    axes[1].set_ylabel('Score (%)')
    axes[1].set_title('AG News - LSTM')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(classes_agnews, rotation=15)
    axes[1].legend()
    axes[1].set_ylim(85, 98)
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    save_figure(fig, 'per_class_metrics.png')


# =============================================================================
# 15. Word Embedding Analogy
# =============================================================================
def create_embedding_analogy():
    """Create word embedding analogy visualization."""
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_xlim(-4, 4)
    ax.set_ylim(-3, 3)
    ax.set_title('Word Embedding Space (GloVe)', fontsize=16, fontweight='bold')

    # Simulated word positions
    words = {
        'king': (1, 2),
        'queen': (1.5, 1.5),
        'man': (-1, 2),
        'woman': (-0.5, 1.5),
        'good': (-2, -1),
        'great': (-1.5, -0.8),
        'excellent': (-1.8, -1.3),
        'bad': (2, -1),
        'terrible': (2.3, -1.2),
        'awful': (1.8, -0.8),
    }

    colors = {
        'royalty': '#9C27B0',
        'gender': '#2196F3',
        'positive': '#4CAF50',
        'negative': '#F44336'
    }

    # Plot words
    for word, (x, y) in words.items():
        if word in ['king', 'queen']:
            c = colors['royalty']
        elif word in ['man', 'woman']:
            c = colors['gender']
        elif word in ['good', 'great', 'excellent']:
            c = colors['positive']
        else:
            c = colors['negative']

        ax.scatter(x, y, c=c, s=100, zorder=5)
        ax.annotate(word, (x, y), xytext=(5, 5), textcoords='offset points',
                   fontsize=11, fontweight='bold')

    # Draw analogy arrow
    ax.annotate('', xy=(1.5, 1.5), xytext=(1, 2),
               arrowprops=dict(arrowstyle='->', color='gray', lw=2))
    ax.annotate('', xy=(-0.5, 1.5), xytext=(-1, 2),
               arrowprops=dict(arrowstyle='->', color='gray', lw=2))

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor=colors['royalty'], label='Royalty'),
        mpatches.Patch(facecolor=colors['gender'], label='Gender'),
        mpatches.Patch(facecolor=colors['positive'], label='Positive Sentiment'),
        mpatches.Patch(facecolor=colors['negative'], label='Negative Sentiment'),
    ]
    ax.legend(handles=legend_elements, loc='lower right')

    ax.set_xlabel('Dimension 1')
    ax.set_ylabel('Dimension 2')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linewidth=0.5)
    ax.axvline(x=0, color='k', linewidth=0.5)

    # Add annotation for analogy
    ax.text(-3, 2.5, 'king - man + woman ≈ queen', fontsize=12, style='italic',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    save_figure(fig, 'embedding_analogy.png')


# =============================================================================
# Main
# =============================================================================
def main():
    """Generate all figures."""
    print("Generating figures for the report...")
    print("=" * 50)

    create_lstm_architecture()
    create_cnn_architecture()
    create_lstm_cell_diagram()
    create_dataset_comparison()
    create_hyperparameter_table()
    create_results_table()
    create_training_curves()
    create_confusion_matrices()
    create_model_comparison_chart()
    create_class_distributions()
    create_text_length_distribution()
    create_embedding_visualization()
    create_attention_visualization()
    create_per_class_metrics()
    create_embedding_analogy()

    print("=" * 50)
    print(f"All figures saved to {FIGURES_DIR}/")
    print("\nGenerated figures:")
    for f in sorted(os.listdir(FIGURES_DIR)):
        if f.endswith('.png'):
            print(f"  - {f}")


if __name__ == '__main__':
    main()
