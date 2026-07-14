import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "outputs/attention_logs/training_log.csv"
)

plt.figure(figsize=(8,5))

plt.plot(
    df["Epoch"],
    df["Generator Loss"],
    label="Generator"
)

plt.plot(
    df["Epoch"],
    df["Discriminator Loss"],
    label="Discriminator"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title(
    "Attention GAN Training Loss"
)

plt.legend()

plt.grid(True)

plt.savefig(
    "outputs/attention_loss.png"
)

plt.show()