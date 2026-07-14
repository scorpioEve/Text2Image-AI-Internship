from collections import Counter

import numpy as np

from shared.datasets.flickr_loader import Flickr8kDataset


def main():

    dataset = Flickr8kDataset()

    captions = dataset.captions()

    caption_lengths = [len(c.split()) for c in captions]

    widths = []
    heights = []

    print("Calculating image statistics...")

    unique_images = dataset.df["image"].unique()

    for image_name in unique_images:

        idx = dataset.df[dataset.df["image"] == image_name].index[0]

        image = dataset.get_item(idx)["image"]

        w, h = image.size

        widths.append(w)
        heights.append(h)

    words = []

    for caption in captions:
        words.extend(caption.lower().split())

    vocab = Counter(words)

    print("\n========== DATASET REPORT ==========\n")

    print(f"Unique Images          : {len(unique_images)}")
    print(f"Total Captions         : {len(captions)}")
    print(f"Average Caption Length : {np.mean(caption_lengths):.2f} words")
    print(f"Shortest Caption       : {min(caption_lengths)} words")
    print(f"Longest Caption        : {max(caption_lengths)} words")
    print(f"Vocabulary Size        : {len(vocab)}")

    print()

    print(f"Average Width          : {np.mean(widths):.2f}")
    print(f"Average Height         : {np.mean(heights):.2f}")

    print(f"Minimum Width          : {min(widths)}")
    print(f"Maximum Width          : {max(widths)}")

    print(f"Minimum Height         : {min(heights)}")
    print(f"Maximum Height         : {max(heights)}")

    print("\nTop 20 Frequent Words\n")

    for word, freq in vocab.most_common(20):
        print(f"{word:15} {freq}")


if __name__ == "__main__":
    main()