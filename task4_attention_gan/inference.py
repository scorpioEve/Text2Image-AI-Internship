import torch
import matplotlib.pyplot as plt

from task4_attention_gan.generator import Generator
from task4_attention_gan.config import *

LABELS = {
    0: "Circle",
    1: "Square",
    2: "Triangle"
}


def load_model():

    model = Generator().to(DEVICE)

    model.load_state_dict(
        torch.load(
            f"{CHECKPOINT_DIR}/generator_final.pth",
            map_location=DEVICE
        )
    )

    model.eval()

    return model


def generate(label):

    model = load_model()

    noise = torch.randn(
        1,
        LATENT_DIM
    ).to(DEVICE)

    label_tensor = torch.tensor(
        [label]
    ).to(DEVICE)

    with torch.no_grad():

        image = model(
            noise,
            label_tensor
        )

    image = image.squeeze().cpu()

    plt.imshow(
        image,
        cmap="gray"
    )

    plt.title(
        LABELS[label]
    )

    plt.axis("off")

    plt.show()


if __name__ == "__main__":

    print("\nAvailable Labels")

    for k, v in LABELS.items():

        print(f"{k} -> {v}")

    choice = int(
        input("\nEnter Label : ")
    )

    generate(choice)