"""
CNN-based text classifier implementation for comparison.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class CNNClassifier(nn.Module):
    """
    CNN classifier for text classification.

    Architecture:
    - Embedding layer
    - Multiple parallel Conv1d layers with different kernel sizes
    - Max pooling
    - Dropout
    - Fully connected layer
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        num_classes: int = 2,
        num_filters: int = 100,
        filter_sizes: List[int] = None,
        dropout: float = 0.5,
        padding_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = False
    ):
        """
        Initialize the CNN classifier.

        Args:
            vocab_size: Size of the vocabulary
            embedding_dim: Dimension of word embeddings
            num_classes: Number of output classes
            num_filters: Number of filters per filter size
            filter_sizes: List of filter sizes (kernel sizes)
            dropout: Dropout probability
            padding_idx: Index of padding token
            pretrained_embeddings: Optional pretrained embedding weights
            freeze_embeddings: Whether to freeze embedding layer
        """
        super(CNNClassifier, self).__init__()

        if filter_sizes is None:
            filter_sizes = [3, 4, 5]

        self.filter_sizes = filter_sizes
        self.num_filters = num_filters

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

        # Convolutional layers with different filter sizes
        self.convs = nn.ModuleList([
            nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=fs
            )
            for fs in filter_sizes
        ])

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # Fully connected layer
        self.fc = nn.Linear(num_filters * len(filter_sizes), num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.

        Args:
            x: Input tensor of shape (batch_size, seq_length)

        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Embedding: (batch_size, seq_length) -> (batch_size, seq_length, embedding_dim)
        embedded = self.embedding(x)

        # Transpose for conv1d: (batch_size, embedding_dim, seq_length)
        embedded = embedded.transpose(1, 2)

        # Apply convolutions and max pooling
        conv_outputs = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            conv_outputs.append(pooled)

        # Concatenate all pooled outputs: (batch_size, num_filters * len(filter_sizes))
        cat = torch.cat(conv_outputs, dim=1)

        # Apply dropout
        cat = self.dropout(cat)

        # Fully connected layer: (batch_size, num_classes)
        output = self.fc(cat)

        return output

    def get_feature_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Get feature maps for visualization.

        Args:
            x: Input tensor of shape (batch_size, seq_length)

        Returns:
            List of feature maps for each filter size
        """
        embedded = self.embedding(x)
        embedded = embedded.transpose(1, 2)

        feature_maps = []
        for conv in self.convs:
            conv_out = F.relu(conv(embedded))
            feature_maps.append(conv_out)

        return feature_maps


class TextCNNWithBatchNorm(nn.Module):
    """
    Enhanced CNN classifier with batch normalization.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 300,
        num_classes: int = 2,
        num_filters: int = 128,
        filter_sizes: List[int] = None,
        dropout: float = 0.5,
        padding_idx: int = 0,
        pretrained_embeddings: Optional[torch.Tensor] = None
    ):
        super(TextCNNWithBatchNorm, self).__init__()

        if filter_sizes is None:
            filter_sizes = [2, 3, 4, 5]

        self.filter_sizes = filter_sizes
        self.num_filters = num_filters

        # Embedding layer
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx
        )

        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(pretrained_embeddings)

        # Convolutional layers with batch normalization
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        for fs in filter_sizes:
            self.convs.append(
                nn.Conv1d(embedding_dim, num_filters, kernel_size=fs)
            )
            self.bns.append(nn.BatchNorm1d(num_filters))

        # Dropout and fully connected layers
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(num_filters * len(filter_sizes), 256)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with batch normalization."""
        embedded = self.embedding(x)
        embedded = embedded.transpose(1, 2)

        conv_outputs = []
        for conv, bn in zip(self.convs, self.bns):
            conv_out = conv(embedded)
            conv_out = bn(conv_out)
            conv_out = F.relu(conv_out)
            pooled = F.max_pool1d(conv_out, conv_out.size(2)).squeeze(2)
            conv_outputs.append(pooled)

        cat = torch.cat(conv_outputs, dim=1)
        cat = self.dropout(cat)

        hidden = F.relu(self.fc1(cat))
        hidden = self.dropout(hidden)
        output = self.fc2(hidden)

        return output
