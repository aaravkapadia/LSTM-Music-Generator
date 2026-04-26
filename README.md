# LSTM Folk Music Generator

A character-level LSTM neural network that generates original folk music in ABC notation, trained on the Nottingham Music Database. Built with PyTorch with full experiment tracking via CometML.

## How It Works

The model treats music as a sequence of characters in [ABC notation](https://abcnotation.com/) — a text-based format for representing sheet music. It learns the statistical structure of folk melodies character by character, then generates new music autoregressively from a seed string.

**Architecture:**
- Character embedding layer (256-dim)
- Single-layer LSTM (1024 hidden units)
- Linear projection to vocab size
- Trained with cross-entropy loss + gradient clipping (max norm 5.0)

**Pipeline:** Raw ABC text → character vocab → vectorized sequences → LSTM training → text generation → ABC sanitization → MIDI export

## Project Structure

```
lstm-music-generator/
├── main.py              # Entry point (train or generate)
├── config.py            # Hyperparameters and paths
├── requirements.txt
├── .env.example         # API key template
├── src/
│   ├── model.py         # LSTMModel architecture
│   ├── dataset.py       # Vocab, vectorization, batching
│   ├── train.py         # Training loop + CometML logging
│   └── generate.py      # Text generation + MIDI export
├── data/
│   └── README.md        # Instructions to download dataset
└── outputs/             # Generated .abc and .mid files
```

## Setup

**1. Clone and install dependencies**
```bash
git clone https://github.com/yourusername/lstm-music-generator.git
cd lstm-music-generator
pip install -r requirements.txt
```

**2. Set up your API key**
```bash
cp .env.example .env
# Edit .env and add your CometML API key
```

**3. Download the dataset**
```bash
# See data/README.md for instructions
curl -o data/songs.abc https://raw.githubusercontent.com/jukedeck/nottingham-dataset/master/data/nottingham.abc
```

## Usage

**Train the model:**
```bash
python main.py --mode train
```
Checkpoints are saved every 100 steps to `training_checkpoints/`. Loss is logged to CometML.

**Generate a new song:**
```bash
python main.py --mode generate
python main.py --mode generate --length 2000
python main.py --mode generate --seed "X:1\nT:My Tune\n"
```
Output is saved as both `.abc` and `.mid` in `outputs/`.

## Hyperparameters

All hyperparameters are in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `epochs` | 1000 | Training steps |
| `batch_size` | 8 | Sequences per batch |
| `seq_length` | 100 | Characters per sequence |
| `learning_rate` | 1e-3 | Adam learning rate |
| `embedding_dim` | 256 | Character embedding size |
| `hidden_size` | 1024 | LSTM hidden units |

## Experiment Tracking

Training metrics are logged to [CometML](https://www.comet.com/). Set your `COMET_API_KEY` in `.env` to enable tracking. Each run logs all hyperparameters and per-step loss.

## Example Output

```
X:1
T:Generated Tune
M:4/4
L:1/8
K:G
|:GFG2 ABcA|BGAF GFED|...
```

## Tech Stack

Python · PyTorch · NumPy · music21 · CometML · tqdm
