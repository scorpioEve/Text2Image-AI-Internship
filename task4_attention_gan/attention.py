import torch
import torch.nn as nn


class SelfAttention(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.query = nn.Conv2d(channels, channels // 8, 1)

        self.key = nn.Conv2d(channels, channels // 8, 1)

        self.value = nn.Conv2d(channels, channels, 1)

        self.gamma = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):

        batch, channels, width, height = x.size()

        query = self.query(x).view(
            batch,
            -1,
            width * height
        )

        key = self.key(x).view(
            batch,
            -1,
            width * height
        )

        energy = torch.bmm(
            query.permute(0, 2, 1),
            key
        )

        attention = self.softmax(energy)

        value = self.value(x).view(
            batch,
            channels,
            width * height
        )

        out = torch.bmm(
            value,
            attention.permute(0, 2, 1)
        )

        out = out.view(
            batch,
            channels,
            width,
            height
        )

        out = self.gamma * out + x

        return out
if __name__ == "__main__":

    attention = SelfAttention(64)

    x = torch.randn(
        4,
        64,
        32,
        32
    )

    y = attention(x)

    print(y.shape)