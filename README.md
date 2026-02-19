# Text Classification: LSTM vs CNN

Comparison of LSTM and CNN architectures for text classification on IMDb (sentiment analysis) and AG News (topic classification) datasets.

## Project Structure

```
src/
├── data/
│   └── dataset.py        # IMDb and AG News dataset loaders
├── models/
│   ├── lstm_classifier.py  # Bidirectional LSTM with GloVe support
│   └── cnn_classifier.py   # CNN with multi-scale filters
├── utils/
│   ├── preprocessing.py    # Text cleaning and tokenization
│   └── metrics.py          # Metrics and visualization utilities
├── train.py                # Training script
├── evaluate.py             # Evaluation script
└── generate_figures.py     # Figure generation for report
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

**Training:**
```bash
python -m src.train --dataset imdb --model lstm --epochs 10
python -m src.train --dataset imdb --model cnn --epochs 10
```

**Evaluation:**
```bash
python -m src.evaluate --dataset imdb --model lstm
python -m src.evaluate --dataset imdb --compare
```

**Generate figures:**
```bash
python -m src.generate_figures
```

## Models

- **LSTM** — bidirectional, 2 layers, optional GloVe embeddings (300d)
- **CNN** — parallel Conv1d with filter sizes [3, 4, 5], optional batch normalization
