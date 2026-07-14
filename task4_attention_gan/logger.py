import csv
import os

from task4_attention_gan.config import LOG_DIR

os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = os.path.join(
    LOG_DIR,
    "training_log.csv"
)


def create_logger():

    with open(LOG_FILE, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "Epoch",
            "Generator Loss",
            "Discriminator Loss"
        ])


def log(epoch, g_loss, d_loss):

    with open(LOG_FILE, "a", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            epoch,
            g_loss,
            d_loss
        ])