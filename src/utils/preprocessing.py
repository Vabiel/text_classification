"""
Text preprocessing utilities for text classification.
"""

import re
import string
from typing import List, Optional


class TextPreprocessor:
    """
    Text preprocessing class for cleaning and tokenizing text data.
    """

    def __init__(
        self,
        lowercase: bool = True,
        remove_html: bool = True,
        remove_special_chars: bool = True,
        remove_numbers: bool = False,
        min_token_length: int = 1
    ):
        """
        Initialize the text preprocessor.

        Args:
            lowercase: Convert text to lowercase
            remove_html: Remove HTML tags
            remove_special_chars: Remove special characters
            remove_numbers: Remove numeric characters
            min_token_length: Minimum length of tokens to keep
        """
        self.lowercase = lowercase
        self.remove_html = remove_html
        self.remove_special_chars = remove_special_chars
        self.remove_numbers = remove_numbers
        self.min_token_length = min_token_length

        # Compile regex patterns for efficiency
        self.html_pattern = re.compile(r'<[^>]+>')
        self.url_pattern = re.compile(r'http\S+|www\.\S+')
        self.special_char_pattern = re.compile(r'[^\w\s]')
        self.number_pattern = re.compile(r'\d+')
        self.whitespace_pattern = re.compile(r'\s+')

    def clean_text(self, text: str) -> str:
        """
        Clean a single text string.

        Args:
            text: Input text string

        Returns:
            Cleaned text string
        """
        if not isinstance(text, str):
            return ""

        # Remove URLs
        text = self.url_pattern.sub(' ', text)

        # Remove HTML tags
        if self.remove_html:
            text = self.html_pattern.sub(' ', text)

        # Convert to lowercase
        if self.lowercase:
            text = text.lower()

        # Remove special characters
        if self.remove_special_chars:
            text = self.special_char_pattern.sub(' ', text)

        # Remove numbers
        if self.remove_numbers:
            text = self.number_pattern.sub(' ', text)

        # Normalize whitespace
        text = self.whitespace_pattern.sub(' ', text)

        return text.strip()

    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.

        Args:
            text: Input text string

        Returns:
            List of tokens
        """
        # Clean text first
        cleaned_text = self.clean_text(text)

        # Simple whitespace tokenization
        tokens = cleaned_text.split()

        # Filter by minimum token length
        if self.min_token_length > 1:
            tokens = [t for t in tokens if len(t) >= self.min_token_length]

        return tokens

    def process_batch(self, texts: List[str]) -> List[List[str]]:
        """
        Process a batch of texts.

        Args:
            texts: List of text strings

        Returns:
            List of tokenized texts
        """
        return [self.tokenize(text) for text in texts]


def build_vocabulary(
    tokenized_texts: List[List[str]],
    max_vocab_size: Optional[int] = None,
    min_freq: int = 1,
    special_tokens: List[str] = None
) -> dict:
    """
    Build vocabulary from tokenized texts.

    Args:
        tokenized_texts: List of tokenized texts
        max_vocab_size: Maximum vocabulary size (None for unlimited)
        min_freq: Minimum frequency for a token to be included
        special_tokens: List of special tokens to add (e.g., <pad>, <unk>)

    Returns:
        Dictionary mapping tokens to indices
    """
    if special_tokens is None:
        special_tokens = ['<pad>', '<unk>']

    # Count token frequencies
    token_freq = {}
    for tokens in tokenized_texts:
        for token in tokens:
            token_freq[token] = token_freq.get(token, 0) + 1

    # Filter by minimum frequency
    token_freq = {k: v for k, v in token_freq.items() if v >= min_freq}

    # Sort by frequency (descending)
    sorted_tokens = sorted(token_freq.items(), key=lambda x: x[1], reverse=True)

    # Limit vocabulary size
    if max_vocab_size is not None:
        max_vocab_size = max_vocab_size - len(special_tokens)
        sorted_tokens = sorted_tokens[:max_vocab_size]

    # Build vocabulary
    vocab = {token: idx for idx, token in enumerate(special_tokens)}
    for token, _ in sorted_tokens:
        vocab[token] = len(vocab)

    return vocab


def texts_to_sequences(
    tokenized_texts: List[List[str]],
    vocab: dict,
    max_length: Optional[int] = None,
    padding: str = 'post',
    truncating: str = 'post'
) -> List[List[int]]:
    """
    Convert tokenized texts to sequences of indices.

    Args:
        tokenized_texts: List of tokenized texts
        vocab: Vocabulary dictionary
        max_length: Maximum sequence length
        padding: Padding type ('pre' or 'post')
        truncating: Truncating type ('pre' or 'post')

    Returns:
        List of sequences
    """
    unk_idx = vocab.get('<unk>', 0)
    pad_idx = vocab.get('<pad>', 0)

    sequences = []
    for tokens in tokenized_texts:
        # Convert tokens to indices
        seq = [vocab.get(token, unk_idx) for token in tokens]

        # Truncate if necessary
        if max_length is not None and len(seq) > max_length:
            if truncating == 'pre':
                seq = seq[-max_length:]
            else:
                seq = seq[:max_length]

        # Pad if necessary
        if max_length is not None and len(seq) < max_length:
            pad_len = max_length - len(seq)
            if padding == 'pre':
                seq = [pad_idx] * pad_len + seq
            else:
                seq = seq + [pad_idx] * pad_len

        sequences.append(seq)

    return sequences
