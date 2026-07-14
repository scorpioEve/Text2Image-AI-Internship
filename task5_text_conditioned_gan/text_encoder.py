from sentence_transformers import SentenceTransformer

# Load the embedding model once
model = SentenceTransformer("all-MiniLM-L6-v2")


def encode_text(text: str):
    """
    Convert a text prompt into a 384-dimensional embedding.
    """
    embedding = model.encode(
        text,
        convert_to_tensor=True
    )

    return embedding


if __name__ == "__main__":

    prompt = "Draw a blue circle"

    embedding = encode_text(prompt)

    print("Prompt :", prompt)
    print("Embedding Shape :", embedding.shape)