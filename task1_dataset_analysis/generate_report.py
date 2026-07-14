from collections import Counter

import numpy as np

from shared.datasets.flickr_loader import Flickr8kDataset


dataset = Flickr8kDataset()

captions = dataset.captions()

caption_lengths = [len(c.split()) for c in captions]

words = []

for c in captions:
    words.extend(c.lower().split())

vocab = Counter(words)

with open(
    "outputs/reports/dataset_report.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write("FLICKR8K DATASET REPORT\n")
    f.write("=" * 40 + "\n\n")

    f.write(f"Unique Images : {dataset.unique_images()}\n")
    f.write(f"Total Captions : {len(dataset)}\n")
    f.write(f"Vocabulary Size : {len(vocab)}\n")
    f.write(
        f"Average Caption Length : {np.mean(caption_lengths):.2f}\n"
    )

    f.write("\nTop 20 Words\n\n")

    for word, freq in vocab.most_common(20):
        f.write(f"{word:15} {freq}\n")

print("Report generated successfully.")