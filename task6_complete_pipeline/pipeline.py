import torch
import matplotlib.pyplot as plt
from typer import prompt

from task4_attention_gan.generator import Generator
from task4_attention_gan.config import *

from task5_text_conditioned_gan.mapper import get_label_from_prompt
from task6_complete_pipeline.utils import clean_text

LABELS = {
    0: "Circle",
    1: "Square",
    2: "Triangle"
}


class TextToImagePipeline:

    def __init__(self):

        self.generator = Generator().to(DEVICE)

        self.generator.load_state_dict(
            torch.load(
                f"{CHECKPOINT_DIR}/generator_final.pth",
                map_location=DEVICE
            )
        )

        self.generator.eval()

    def generate(self, prompt):

        prompt = clean_text(prompt)

        label, score = get_label_from_prompt(prompt)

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

            image = self.generator(
                noise,
                label_tensor
            )

        return image.cpu(), LABELS[label], score


if __name__ == "__main__":

    pipeline = TextToImagePipeline()

    image, shape, score = pipeline.generate(
        "Draw a Circle"
    )

    print(shape)

    print(score)

    plt.imshow(
        image.squeeze(),
        cmap="gray"
    )

    plt.axis("off")

    plt.show()