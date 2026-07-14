from collections import Counter

import matplotlib.pyplot as plt

from shared.datasets.flickr_loader import Flickr8kDataset


dataset = Flickr8kDataset()

captions = dataset.captions()

caption_lengths = [len(c.split()) for c in captions]

# ------------------------
# Caption Length Histogram
# ------------------------

plt.figure(figsize=(8,5))

plt.hist(caption_lengths, bins=20)

plt.title("Caption Length Distribution")

plt.xlabel("Number of Words")

plt.ylabel("Frequency")

plt.savefig("outputs/plots/caption_length_histogram.png")

plt.close()

# ------------------------
# Top 20 Words
# ------------------------

words = []

for caption in captions:
    words.extend(caption.lower().split())

counter = Counter(words)

top = counter.most_common(20)

labels = [x[0] for x in top]

values = [x[1] for x in top]

plt.figure(figsize=(10,6))

plt.bar(labels, values)

plt.xticks(rotation=60)

plt.title("Top 20 Most Frequent Words")

plt.tight_layout()

plt.savefig("outputs/plots/top_words.png")

plt.close()

print("Plots saved successfully.")