import torch
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA

embeddings = torch.load(
    "outputs/embeddings/flickr8k_embeddings.pt"
)

pca = PCA(n_components=2)

points = pca.fit_transform(embeddings.numpy())

plt.figure(figsize=(8, 6))

plt.scatter(points[:, 0], points[:, 1], s=5)

plt.title("BERT Embedding Visualization (PCA)")

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")

plt.savefig("outputs/plots/bert_embeddings_pca.png")

plt.show()