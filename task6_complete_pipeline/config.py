import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LATENT_DIM = 100