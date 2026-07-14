import torch
import torch.nn as nn

from task3_cgan.config import NUM_CLASSES


class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.label_embedding = nn.Embedding(NUM_CLASSES, 64 * 64)

        self.net = nn.Sequential(

            nn.Conv2d(2, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Flatten(),

            nn.Linear(256 * 8 * 8, 1),

            nn.Sigmoid()

        )

    def forward(self, image, labels):

        label_map = self.label_embedding(labels)

        label_map = label_map.view(-1, 1, 64, 64)

        x = torch.cat([image, label_map], dim=1)

        return self.net(x)


if __name__ == "__main__":

    model = Discriminator()

    images = torch.randn(4, 1, 64, 64)

    labels = torch.tensor([0, 1, 2, 0])

    output = model(images, labels)

    print(output.shape)