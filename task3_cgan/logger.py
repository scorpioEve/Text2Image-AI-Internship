import csv
import os

LOG_DIR = "outputs/logs"
LOG_FILE = os.path.join(LOG_DIR, "training_log.csv")


def create_logger():

    os.makedirs(LOG_DIR, exist_ok=True)

    if not os.path.exists(LOG_FILE):

        with open(LOG_FILE, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "Epoch",
                "Generator Loss",
                "Discriminator Loss"
            ])


def log(epoch, g_loss, d_loss):

    with open(LOG_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            epoch,
            round(g_loss, 4),
            round(d_loss, 4)
        ])