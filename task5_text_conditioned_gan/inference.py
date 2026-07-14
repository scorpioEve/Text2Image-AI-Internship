import torch
import matplotlib.pyplot as plt

from task4_attention_gan.generator import Generator
from task4_attention_gan.config import *

from task5_text_conditioned_gan.mapper import get_label_from_prompt


LABEL_NAMES = {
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


def generate_from_text(prompt):

    label, score = get_label_from_prompt(prompt)

    print(f"\nPrompt          : {prompt}")
    print(f"Predicted Shape : {LABEL_NAMES[label]}")
    print(f"Similarity      : {score:.4f}")

    model = load_model()

    noise = torch.randn(
        1,
        LATENT_DIM,
        device=DEVICE
    )

    label_tensor = torch.tensor(
        [label],
        device=DEVICE
    )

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
        f"{LABEL_NAMES[label]}"
    )

    plt.axis("off")

    plt.show()


if __name__ == "__main__":

    while True:

        prompt = input("\nEnter Prompt (q to quit): ")

        if prompt.lower() == "q":
            break

        generate_from_text(prompt)