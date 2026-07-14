from pathlib import Path
import pandas as pd
from PIL import Image


class Flickr8kDataset:
    def __init__(self, root_dir="data/flickr8k"):
        self.root = Path(root_dir)
        self.image_dir = self.root / "Images"
        self.caption_file = self.root / "captions.txt"

        if not self.caption_file.exists():
            raise FileNotFoundError(
                f"Caption file not found: {self.caption_file}"
            )

        self.df = pd.read_csv(self.caption_file)

    def __len__(self):
        return len(self.df)

    def get_item(self, index):

        row = self.df.iloc[index]

        image_name = row["image"]
        caption = row["caption"]

        image_path = self.image_dir / image_name

        image = Image.open(image_path).convert("RGB")

        return {
            "image": image,
            "caption": caption,
            "image_name": image_name,
            "image_path": str(image_path),
        }

    def unique_images(self):
        return self.df["image"].nunique()

    def captions(self):
        return self.df["caption"].tolist()