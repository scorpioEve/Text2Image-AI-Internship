from pathlib import Path
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LATENT_DIM = 100

CHECKPOINT_DIR = Path(
    "outputs/task4_attention_gan/checkpoints"
)

OUTPUT_DIR = Path(
    "outputs/task5_text_conditioned_gan"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)