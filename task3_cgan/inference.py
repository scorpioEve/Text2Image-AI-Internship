import os
import torch
import matplotlib.pyplot as plt

from task3_cgan.models.generator import Generator
from task3_cgan.config import DEVICE, LATENT_DIM, CHECKPOINT_DIR

LABEL_MAP = {
    0: "Circle",
    1: "Square",
    2: "Triangle"
}


def load_generator():

    model = Generator().to(DEVICE)

    checkpoint = os.path.join(
        CHECKPOINT_DIR,
        "generator_final.pth"
    )

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=DEVICE
        )
    )

    model.eval()

    return model


def generate_image(label):

    generator = load_generator()

    noise = torch.randn(1, LATENT_DIM).to(DEVICE)

    label = torch.tensor([label]).to(DEVICE)

    with torch.no_grad():

        image = generator(
            noise,
            label
        )

    image = image.squeeze().cpu()

    plt.figure(figsize=(4,4))

    plt.imshow(image, cmap="gray")

    plt.title(LABEL_MAP[int(label)])

    plt.axis("off")

    plt.show()


if __name__ == "__main__":

    print("\nChoose Shape")

    print("0 -> Circle")
    print("1 -> Square")
    print("2 -> Triangle")

    choice = int(input("\nEnter Label : "))

    generate_image(choice)