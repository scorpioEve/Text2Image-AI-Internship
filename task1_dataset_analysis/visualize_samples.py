import random

import matplotlib.pyplot as plt

from shared.datasets.flickr_loader import Flickr8kDataset


def main():

    dataset = Flickr8kDataset()

    indices = random.sample(range(len(dataset)), 6)

    fig, axes = plt.subplots(2, 3, figsize=(14, 10))

    axes = axes.flatten()

    for ax, idx in zip(axes, indices):

        sample = dataset.get_item(idx)

        ax.imshow(sample["image"])

        caption = sample["caption"]

        if len(caption) > 60:
            caption = caption[:60] + "..."

        ax.set_title(caption, fontsize=9)

        ax.axis("off")

    plt.tight_layout()

    plt.show()


if __name__ == "__main__":
    main()