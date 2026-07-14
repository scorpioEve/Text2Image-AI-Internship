from shared.datasets.flickr_loader import Flickr8kDataset


def main():

    dataset = Flickr8kDataset()

    print("=" * 50)
    print("FLICKR8K DATASET ANALYSIS")
    print("=" * 50)

    print(f"Total Captions : {len(dataset)}")
    print(f"Unique Images  : {dataset.unique_images()}")

    sample = dataset.get_item(0)

    print("\nFirst Sample")
    print("-" * 50)
    print("Image :", sample["image_name"])
    print("Caption :", sample["caption"])
    print("Resolution :", sample["image"].size)


if __name__ == "__main__":
    main()