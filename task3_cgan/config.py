import torch

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Dataset
IMAGE_SIZE = 64
NUM_CLASSES = 3

LABELS = {
    0: "circle",
    1: "square",
    2: "triangle"
}

# Model
LATENT_DIM = 100

# Training
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.0002
BETA1 = 0.5

# Save Paths
CHECKPOINT_DIR = "outputs/checkpoints"
GENERATED_DIR = "outputs/generated_shapes"