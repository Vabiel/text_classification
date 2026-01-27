"""
LSTM-based text classifier implementation.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
import numpy as np


class LSTMClassifier(nn.Module):
    """
    Bidirectional LSTM classifier for text classification.

    Architecture:
    - Embedding layer (optionally initialized with GloVe)
    - Bidirectional LSTM layers
    - Dropout for regularization
    - Fully connected layer for classification
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 2,
        dropout: float = 0.5,
        bidirectional: bool = True,
        padding_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = False
    ):
        """
        Initialize the LSTM classifier.

        Args:
            vocab_size: Size of the vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_dim: Hidden dimension of LSTM
            num_layers: Number of LSTM layers
            num_classes: Number of output classes
            dropout: Dropout probability
            bidirectional: Whether to use bidirectional LSTM
            padding_idx: Index of padding token
            pretrained_embeddings: Optional pretrained embedding weights
            freeze_embeddings: Whether to freeze embedding layer
        """
        super(LSTMClassifier, self).__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )

        # Initialize with pretrained embeddings if provided
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)
            if freeze_embeddings:
                self.embedding.weight.requires_grad = False

        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # Fully connected layer
        fc_input_dim = hidden_dim * self.num_directions
        self.fc = nn.Linear(fc_input_dim, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        lengths: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of the model.

        Args:
            x: Input tensor of shape (batch_size, seq_length)
            lengths: Optional tensor of actual sequence lengths

        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        batch_size = x.size(0)

        # Embedding: (batch_size, seq_length) -> (batch_size, seq_length, embedding_dim)
        embedded = self.embedding(x)
        embedded = self.dropout(embedded)

        # LSTM: (batch_size, seq_length, embedding_dim) -> (batch_size, seq_length, hidden_dim * num_directions)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            lstm_out, (hidden, cell) = self.lstm(packed)
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out, batch_first=True)
        else:
            lstm_out, (hidden, cell) = self.lstm(embedded)

        # Get the last hidden state from both directions
        if self.bidirectional:
            hidden_forward = hidden[-2, :, :]  # (batch_size, hidden_dim)
            hidden_backward = hidden[-1, :, :]  # (batch_size, hidden_dim)
            hidden_cat = torch.cat([hidden_forward, hidden_backward], dim=1)
        else:
            hidden_cat = hidden[-1, :, :]

        # Apply dropout
        hidden_cat = self.dropout(hidden_cat)

        # Fully connected layer: (batch_size, hidden_dim * num_directions) -> (batch_size, num_classes)
        output = self.fc(hidden_cat)

        return output

    def get_attention_weights(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get attention weights for visualization (simplified version).

        Args:
            x: Input tensor of shape (batch_size, seq_length)

        Returns:
            Tuple of (output logits, attention weights)
        """
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)

        # Simple attention mechanism
        attention_weights = torch.softmax(
            torch.sum(lstm_out, dim=-1), dim=-1
        )

        return self.forward(x), attention_weights


def load_glove_embeddings(
    glove_path: str,
    vocab: dict,
    embedding_dim: int = 300
) -> torch.Tensor:
    """
    Load GloVe embeddings for the vocabulary.

    Args:
        glove_path: Path to GloVe file (e.g., glove.6B.300d.txt)
        vocab: Vocabulary dictionary mapping words to indices
        embedding_dim: Dimension of embeddings

    Returns:
        Embedding tensor of shape (vocab_size, embedding_dim)
    """
    print(f"Loading GloVe embeddings from {glove_path}...")

    vocab_size = len(vocab)
    embeddings = np.random.uniform(-0.25, 0.25, (vocab_size, embedding_dim))

    if '<pad>' in vocab:
        embeddings[vocab['<pad>']] = np.zeros(embedding_dim)

    loaded = 0
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.rstrip().split(' ')
            word = values[0]

            if word in vocab:
                idx = vocab[word]
                vector = np.array(values[1:], dtype=np.float32)

                if len(vector) == embedding_dim:
                    embeddings[idx] = vector
                    loaded += 1

    print(f"Loaded {loaded}/{vocab_size} word vectors ({100*loaded/vocab_size:.1f}%)")

    return torch.tensor(embeddings, dtype=torch.float32)


def download_glove(save_dir: str = './data/glove', embedding_dim: int = 300) -> str:
    """
    Download GloVe embeddings.

    Args:
        save_dir: Directory to save embeddings
        embedding_dim: Embedding dimension (50, 100, 200, or 300)

    Returns:
        Path to the downloaded file
    """
    import os
    import urllib.request
    import zipfile

    os.makedirs(save_dir, exist_ok=True)

    glove_file = os.path.join(save_dir, f'glove.6B.{embedding_dim}d.txt')

    if os.path.exists(glove_file):
        print(f"GloVe embeddings already exist at {glove_file}")
        return glove_file

    url = 'http://nlp.stanford.edu/data/glove.6B.zip'
    zip_path = os.path.join(save_dir, 'glove.6B.zip')

    print(f"Downloading GloVe embeddings from {url}...")
    print("This may take a while (862MB)...")

    try:
        urllib.request.urlretrieve(url, zip_path)

        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(save_dir)

        os.remove(zip_path)
        print(f"GloVe embeddings saved to {glove_file}")

        return glove_file

    except Exception as e:
        print(f"Error downloading GloVe: {e}")
        print("You can manually download from https://nlp.stanford.edu/projects/glove/")
        return None
