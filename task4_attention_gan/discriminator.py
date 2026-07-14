import torch
import torch.nn as nn

from task3_cgan.config import NUM_CLASSES
from task4_attention_gan.attention import SelfAttention


class Discriminator(nn.Module):

    def __init__(self):
        super().__init__()

        self.label_embedding = nn.Embedding(NUM_CLASSES, 64 * 64)

        self.conv1 = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True)
        )

        # Self Attention Layer
        self.attention = SelfAttention(128)

        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 1),
            nn.Sigmoid()
        )

    def forward(self, images, labels):

        label_map = self.label_embedding(labels)

        label_map = label_map.view(-1, 1, 64, 64)

        x = torch.cat([images, label_map], dim=1)

        x = self.conv1(x)

        x = self.conv2(x)

        x = self.attention(x)

        x = self.conv3(x)

        return self.classifier(x)


if __name__ == "__main__":

    model = Discriminator()

    images = torch.randn(4, 1, 64, 64)

    labels = torch.tensor([0, 1, 2, 1])

    output = model(images, labels)

    print(output.shape)