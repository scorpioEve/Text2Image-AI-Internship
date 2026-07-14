from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ShapeDataset(Dataset):
    """
    Dataset loader for generated shapes.

    Folder structure:
    data/generated_shapes/
        circle/
        square/
        triangle/
    """

    classes = {
        "circle": 0,
        "square": 1,
        "triangle": 2,
    }

    def __init__(self, root_dir="data/generated_shapes"):

        self.root = Path(root_dir)

        self.transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])

        self.samples = []

        for class_name, label in self.classes.items():

            folder = self.root / class_name

            for image_path in folder.glob("*.png"):

                self.samples.append(
                    (image_path, label)
                )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path)

        image = self.transform(image)

        return image, label


if __name__ == "__main__":

    dataset = ShapeDataset()

    print("Dataset Size:", len(dataset))

    image, label = dataset[0]

    print(image.shape)
    print(label)