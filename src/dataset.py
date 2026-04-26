import numpy as np
import torch

def load_songs(path: str) -> str:
    """reading ABC notation text from file."""
    with open(path, "r") as f:
        return f.read()


def build_vocab(text: str):
    """
    builds character level vocab mappings from text.

    Returns:
        vocab: sorted list of unique characters
        char2idx: dict mapping char -> int index
        idx2char: numpy array mapping int index -> char
    """
    vocab = sorted(set(text))
    char2idx = {c: i for i, c in enumerate(vocab)}
    idx2char = np.array(vocab)
    return vocab, char2idx, idx2char


def vectorize(text: str, char2idx: dict) -> np.ndarray:
    """convert a string to a numpy array of integer indices."""
    return np.array([char2idx[c] for c in text], dtype=np.int64)


def get_batch(vectorized_songs: np.ndarray, seq_length: int, batch_size: int):
    """
    sample a random batch of (input, target) sequence pairs.
    target is input shifted by one character.

    Returns:
        x_batch: LongTensor of shape (batch_size, seq_length)
        y_batch: LongTensor of shape (batch_size, seq_length)
    """
    n = vectorized_songs.shape[0] - 1
    idx = np.random.choice(n - seq_length, batch_size)
    input_batch  = [vectorized_songs[i:i + seq_length]         for i in idx]
    output_batch = [vectorized_songs[i + 1:i + seq_length + 1] for i in idx]
    x_batch = torch.tensor(np.array(input_batch),  dtype=torch.long)
    y_batch = torch.tensor(np.array(output_batch), dtype=torch.long)
    
    return x_batch, y_batch
