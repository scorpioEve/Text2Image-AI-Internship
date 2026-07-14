from datasets import load_dataset


def load_flowers_dataset():
    """
    Load Oxford 102 Flowers dataset.
    """

    dataset = load_dataset("nelorth/oxford-flowers")

    print("\nDataset Loaded Successfully!")
    print(dataset)

    return dataset


if __name__ == "__main__":
    ds = load_flowers_dataset()