import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "outputs/logs/training_log.csv"
)

plt.figure(figsize=(8,5))

plt.plot(
    df["Epoch"],
    df["Generator Loss"],
    linewidth=2,
    label="Generator"
)

plt.plot(
    df["Epoch"],
    df["Discriminator Loss"],
    linewidth=2,
    label="Discriminator"
)

plt.xlabel("Epoch")

plt.ylabel("Loss")

plt.title("CGAN Training Loss")

plt.legend()

plt.grid()

plt.savefig(
    "outputs/plots/loss_curve.png"
)

plt.show()