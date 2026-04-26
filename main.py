import argparse
import torch
from config import PARAMS, CHECKPOINT_PREFIX, SONGS_PATH
from src.dataset import load_songs, build_vocab, vectorize
from src.model import LSTMModel
from src.train import train
from src.generate import generate_text, sanitize_abc, save_to_midi

def get_device() -> torch.device:
    """
    use cpu if gpu is not available 
    
    Returns:
        device to train on
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def main():
    parser = argparse.ArgumentParser(description="LSTM Folk Music Generator")
    parser.add_argument(
        "--mode",
        choices=["train", "generate"],
        required=True,
        help="'train' to train the model, 'generate' to produce a new song"
    )
    parser.add_argument(
        "--length",
        type=int,
        default=1000,
        help="Number of characters to generate (default: 1000)"
    )
    parser.add_argument(
        "--seed",
        type=str,
        default="X:1\n",
        help="Seed string to prime generation (default: 'X:1\\n')"
    )
    args = parser.parse_args()
    device = get_device()
    text = load_songs(SONGS_PATH)
    vocab, char2idx, idx2char = build_vocab(text)
    vocab_size = len(vocab)
    print(f"Vocab size: {vocab_size} unique characters")
    model = LSTMModel(vocab_size, PARAMS["embedding_dim"], PARAMS["hidden_size"]).to(device)
    if args.mode == "train":
        vectorized = vectorize(text, char2idx)
        train(model, vectorized, device)
    elif args.mode == "generate":
        model.load_state_dict(torch.load(CHECKPOINT_PREFIX, map_location=device))
        print(f"Loaded checkpoint from {CHECKPOINT_PREFIX}")

        raw_text   = generate_text(model, args.seed, char2idx, idx2char, device, args.length)
        clean_text = sanitize_abc(raw_text)
        save_to_midi(clean_text)

if __name__ == "__main__":
    main()
