import torch
import torch.nn.functional as F

from task5_text_conditioned_gan.text_encoder import encode_text

# --------------------------------------------------
# Reference Prompts
# --------------------------------------------------

REFERENCE_PROMPTS = {
    0: "circle",
    1: "square",
    2: "triangle"
}

# --------------------------------------------------
# Encode reference prompts once
# --------------------------------------------------

reference_embeddings = {
    label: encode_text(text)
    for label, text in REFERENCE_PROMPTS.items()
}


def get_label_from_prompt(prompt: str):

    prompt_embedding = encode_text(prompt)

    best_label = None
    best_score = -1

    for label, ref_embedding in reference_embeddings.items():

        score = F.cosine_similarity(
            prompt_embedding.unsqueeze(0),
            ref_embedding.unsqueeze(0)
        ).item()

        if score > best_score:
            best_score = score
            best_label = label

    return best_label, best_score


if __name__ == "__main__":

    while True:

        prompt = input("\nEnter Prompt (q to quit): ")

        if prompt.lower() == "q":
            break

        label, score = get_label_from_prompt(prompt)

        print(f"\nPredicted Label : {label}")
        print(f"Similarity      : {score:.4f}")

        print()

        if label == 0:
            print("Shape : Circle")

        elif label == 1:
            print("Shape : Square")

        else:
            print("Shape : Triangle")