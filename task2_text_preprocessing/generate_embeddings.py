import torch
from tqdm import tqdm

from shared.datasets.flickr_loader import Flickr8kDataset
from shared.embeddings.bert_embedding import BertEmbedder


def main():

    dataset = Flickr8kDataset()
    embedder = BertEmbedder()

    embeddings = []

    print("Generating embeddings...\n")

    for caption in tqdm(dataset.captions()):

        _, embedding = embedder.encode(caption)

        # CLS token embedding
        embeddings.append(embedding[:, 0, :].squeeze(0))

    embeddings = torch.stack(embeddings)

    torch.save(
        embeddings,
        "outputs/embeddings/flickr8k_embeddings.pt"
    )

    print("\nEmbeddings saved successfully.")
    print("Shape:", embeddings.shape)


if __name__ == "__main__":
    main()