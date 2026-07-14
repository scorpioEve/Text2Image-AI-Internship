import torch
import torch.nn as nn

from task3_cgan.config import LATENT_DIM, NUM_CLASSES


class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.label_embedding = nn.Embedding(NUM_CLASSES, 50)

        self.fc = nn.Sequential(
            nn.Linear(LATENT_DIM + 50, 256 * 8 * 8),
            nn.BatchNorm1d(256 * 8 * 8),
            nn.ReLU(True)
        )

        self.net = nn.Sequential(

            nn.ConvTranspose2d(
                256,
                128,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                128,
                64,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(
                64,
                1,
                kernel_size=4,
                stride=2,
                padding=1
            ),
            nn.Tanh()

        )

    def forward(self, noise, labels):

        label_embedding = self.label_embedding(labels)

        x = torch.cat((noise, label_embedding), dim=1)

        x = self.fc(x)

        x = x.view(-1, 256, 8, 8)

        return self.net(x)


if __name__ == "__main__":

    model = Generator()

    noise = torch.randn(4, LATENT_DIM)

    labels = torch.tensor([0, 1, 2, 1])

    fake = model(noise, labels)

    print(fake.shape)