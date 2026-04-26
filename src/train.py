import comet_ml
import os
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
from src.dataset import get_batch
from config import PARAMS, CHECKPOINT_PREFIX, CHECKPOINT_DIR, COMET_API_KEY


def compute_loss(labels: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """
    compute loss(cross entropy) over a batch of sequences.

    Args:
        labels : LongTensor of shape (batch, seq_len)
        logits : FloatTensor of shape (batch, seq_len, vocab_size)
    """
    criterion = nn.CrossEntropyLoss()
    return criterion(logits.view(-1, logits.size(-1)), labels.view(-1))


def train(model: nn.Module, vectorized_songs, device: torch.device):
    """
    run training loop with CometML tracking.

    Args:
        model            : LSTMModel instance
        vectorized_songs : numpy array of integer-encoded song text
        device           : torch device to train on
    """
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    optimizer  = optim.Adam(model.parameters(), lr=PARAMS["learning_rate"])
    experiment = comet_ml.Experiment(
        api_key=COMET_API_KEY,
        project_name="music-generation"
    )
    for param, value in PARAMS.items():
        experiment.log_parameter(param, value)

    history = []

    for step in tqdm(range(PARAMS["epochs"]), desc="Training"):
        x_batch, y_batch = get_batch(
            vectorized_songs,
            PARAMS["seq_length"],
            PARAMS["batch_size"]
        )
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        model.train()
        optimizer.zero_grad()

        logits = model(x_batch)
        loss   = compute_loss(y_batch, logits)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        loss_val = loss.item()
        history.append(loss_val)
        experiment.log_metric("loss", loss_val, step=step)

        if step % 100 == 0:
            torch.save(model.state_dict(), CHECKPOINT_PREFIX)

    torch.save(model.state_dict(), CHECKPOINT_PREFIX)
    experiment.end()
    print(f"Training complete. Final loss: {history[-1]:.4f}")
    return history
