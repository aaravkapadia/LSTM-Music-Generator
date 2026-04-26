import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """
    character-level LSTM model for ABC music generation.

    Args:
        vocab_size: number of unique characters in the vocabulary
        embedding_dim: size of character embedding vectors
        hidden_size: number of hidden units in the LSTM
    """

    def __init__(self, vocab_size: int, embedding_dim: int, hidden_size: int):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.embedding   = nn.Embedding(vocab_size, embedding_dim)
        self.lstm        = nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        self.fc          = nn.Linear(hidden_size, vocab_size)

    def init_hidden(self, batch_size: int, device: torch.device):
        """return zeroed (h_0, c_0) tensors for a fresh sequence."""
        zeros = torch.zeros(1, batch_size, self.hidden_size).to(device)
        return (zeros, zeros)

    def forward(self, x: torch.Tensor, state=None, return_state: bool = False):
        """
        Args:
            x: LongTensor of shape (batch, seq_len)
            state: optional (h, c) tuple to continue from a previous step
            return_state: if True, return (logits, state); otherwise just logits

        Returns:
            logits of shape (batch, seq_len, vocab_size), optionally with state
        """
        x = self.embedding(x)
        if state is None:
            state = self.init_hidden(x.size(0), x.device)
        out, state = self.lstm(x, state)
        out = self.fc(out)
        return out if not return_state else (out, state)
