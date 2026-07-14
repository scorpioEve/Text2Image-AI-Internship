from shared.embeddings.bert_embedding import BertEmbedder


def main():

    text = "A little girl climbing the stairs to her playhouse."

    embedder = BertEmbedder()

    inputs, embedding = embedder.encode(text)

    print("=" * 50)
    print("TEXT")
    print("=" * 50)
    print(text)

    print("\nInput IDs")
    print(inputs["input_ids"])

    print("\nAttention Mask")
    print(inputs["attention_mask"])

    print("\nEmbedding Shape")
    print(embedding.shape)


if __name__ == "__main__":
    main()