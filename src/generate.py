import os
import re
import numpy as np
import torch
from tqdm import tqdm
from music21 import converter
from src.dataset import vectorize
from config import OUTPUTS_DIR

def generate_text(
    model,
    start_string: str,
    char2idx: dict,
    idx2char: np.ndarray,
    device: torch.device,
    generation_length: int = 1000
) -> str:
    """
    generates ABC notation text.

    Args:
        model: trained Model
        start_string: seed text to prime the model
        char2idx: dict mapping char -> int index
        idx2char: numpy array mapping int index -> char
        device: torch device
        generation_length: number of characters to generate

    Returns:
        generated string of ABC notation text
    """
    model.eval()
    input_idx = vectorize(start_string, char2idx)
    input_idx = torch.tensor(np.array([input_idx]), dtype=torch.long).to(device)
    state     = model.init_hidden(1, device)
    generated = []
    with torch.no_grad():
        for _ in tqdm(range(generation_length), desc="Generating"):
            logits, state = model(input_idx, state, return_state=True)
            logits        = logits[:, -1, :]
            probs         = torch.softmax(logits, dim=-1)
            input_idx     = torch.multinomial(probs, num_samples=1)
            generated.append(idx2char[input_idx.item()])

    return start_string + "".join(generated)


def sanitize_abc(abc_text: str) -> str:
    """
    Clean up raw generated ABC notation so it can be parsed by music21.
    Strips invalid characters and ensures required header fields are present.
    """
    # Remove characters outside the ABC notation alphabet
    abc_text = re.sub(r'[^A-Ga-gzZ|:\[\]/0-9_=^,\'>\nKMLTX ]', '', abc_text)
    # Remove accidentals not followed by a note
    abc_text = re.sub(r'(\^|_|=)(?![A-Ga-g])', '', abc_text)
    #remove invalid meter specifications (e.g. M:4/4/4) and keep only the first two numbers
    abc_text = re.sub(r'M:(\d+)\/(\d+)[\/\d]*', r'M:\1/\2', abc_text)
    # Keep only the first tune if multiple were generated
    parts    = abc_text.split("\nX:")
    abc_text = parts[0] if len(parts) == 1 else "X:" + parts[1]

    if not abc_text.startswith("X:"):
        abc_text = "X:1\n" + abc_text

    # Ensure required headers are present
    if "T:" not in abc_text:
        abc_text = abc_text.replace("X:1\n", "X:1\nT:Generated Tune\n")
    if "M:" not in abc_text:
        abc_text = abc_text.replace("T:", "M:4/4\nT:")
    if "L:" not in abc_text:
        abc_text = abc_text.replace("M:", "L:1/8\nM:")
    if "K:" not in abc_text:
        abc_text += "\nK:C\n"
    return abc_text.strip()


def save_to_midi(abc_text: str, output_dir: str = OUTPUTS_DIR) -> str:
    """
    Write sanitized ABC text to file and convert to MIDI.

    Args:
        abc_text   : cleaned ABC notation string
        output_dir : directory to write .abc and .mid files

    Returns:
        Path to the saved MIDI file.
    """
    os.makedirs(output_dir, exist_ok=True)
    abc_path  = os.path.join(output_dir, "generated_song.abc")
    midi_path = os.path.join(output_dir, "generated_song.mid")
    with open(abc_path, "w") as f:
        f.write(abc_text)
    score = converter.parse(abc_path)
    score.write("midi", midi_path)
    print(f"Saved ABC  -> {abc_path}")
    print(f"Saved MIDI -> {midi_path}")
    return midi_path
