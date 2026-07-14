import torch

# -----------------------
# Device
# -----------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------
# Dataset
# -----------------------
IMAGE_SIZE = 64
NUM_CLASSES = 3
LATENT_DIM = 100

# -----------------------
# Training
# -----------------------
BATCH_SIZE = 64
EPOCHS = 50

LEARNING_RATE = 0.0002
BETA1 = 0.5

# -----------------------
# Outputs
# -----------------------
CHECKPOINT_DIR = "outputs/attention_checkpoints"

GENERATED_DIR = "outputs/attention_generated"

LOG_DIR = "outputs/attention_logs"