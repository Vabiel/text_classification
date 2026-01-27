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
