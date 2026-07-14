import torch
import torch.nn as nn

from task3_cgan.config import LATENT_DIM, NUM_CLASSES
from task4_attention_gan.attention import SelfAttention


class Generator(nn.Module):

    def __init__(self):
        super().__init__()

        self.label_embedding = nn.Embedding(NUM_CLASSES, 50)

        self.fc = nn.Sequential(
            nn.Linear(LATENT_DIM + 50, 256 * 8 * 8),
            nn.BatchNorm1d(256 * 8 * 8),
            nn.ReLU(True)
        )

        self.deconv1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True)
        )

        # Self Attention Layer
        self.attention = SelfAttention(128)

        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True)
        )

        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(64, 1, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, noise, labels):

        labels = self.label_embedding(labels)

        x = torch.cat((noise, labels), dim=1)

        x = self.fc(x)

        x = x.view(-1, 256, 8, 8)

        x = self.deconv1(x)

        x = self.attention(x)

        x = self.deconv2(x)

        x = self.deconv3(x)

        return x


if __name__ == "__main__":

    model = Generator()

    noise = torch.randn(4, LATENT_DIM)

    labels = torch.tensor([0, 1, 2, 0])

    output = model(noise, labels)

    print(output.shape)