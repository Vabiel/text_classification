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
