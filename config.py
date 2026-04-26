import os
from dotenv import load_dotenv
load_dotenv()
COMET_API_KEY = os.getenv("COMET_API_KEY")

SONGS_PATH = os.path.join("data", "songs.abc")
CHECKPOINT_DIR = "training_checkpoints"
CHECKPOINT_PREFIX = os.path.join(CHECKPOINT_DIR, "my_ckpt")
OUTPUTS_DIR = "outputs"

PARAMS = {
    "epochs":        1000,
    "batch_size":    8,
    "seq_length":    100,
    "learning_rate": 1e-3,
    "embedding_dim": 256,
    "hidden_size":   1024,
}
