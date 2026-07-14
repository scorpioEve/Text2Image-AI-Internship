import os

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision.utils import save_image

from tqdm import tqdm

from task3_cgan.dataset import ShapeDataset

from task4_attention_gan.generator import Generator
from task4_attention_gan.discriminator import Discriminator

from task4_attention_gan.logger import create_logger, log
from task4_attention_gan.config import *


os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(GENERATED_DIR, exist_ok=True)

create_logger()

dataset = ShapeDataset()

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

criterion = nn.BCELoss()

optimizer_G = optim.Adam(
    generator.parameters(),
    lr=LEARNING_RATE,
    betas=(BETA1, 0.999)
)

optimizer_D = optim.Adam(
    discriminator.parameters(),
    lr=LEARNING_RATE,
    betas=(BETA1, 0.999)
)

print(f"\nTraining Attention GAN on {DEVICE}\n")

for epoch in range(EPOCHS):

    progress = tqdm(loader)

    g_running = 0
    d_running = 0

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        batch = images.size(0)

        real = torch.ones(batch, 1).to(DEVICE)
        fake = torch.zeros(batch, 1).to(DEVICE)

        ###################################
        # Generator
        ###################################

        optimizer_G.zero_grad()

        noise = torch.randn(
            batch,
            LATENT_DIM,
            device=DEVICE
        )

        fake_images = generator(
            noise,
            labels
        )

        g_loss = criterion(
            discriminator(fake_images, labels),
            real
        )

        g_loss.backward()

        optimizer_G.step()

        ###################################
        # Discriminator
        ###################################

        optimizer_D.zero_grad()

        real_loss = criterion(
            discriminator(images, labels),
            real
        )

        fake_loss = criterion(
            discriminator(fake_images.detach(), labels),
            fake
        )

        d_loss = (real_loss + fake_loss) / 2

        d_loss.backward()

        optimizer_D.step()

        g_running += g_loss.item()
        d_running += d_loss.item()

        progress.set_description(
            f"Epoch {epoch+1}/{EPOCHS}"
        )

        progress.set_postfix(
            G=f"{g_loss.item():.3f}",
            D=f"{d_loss.item():.3f}"
        )

    ###################################
    # Save Samples
    ###################################

    with torch.no_grad():

        noise = torch.randn(
            9,
            LATENT_DIM,
            device=DEVICE
        )

        labels = torch.tensor(
            [
                0,0,0,
                1,1,1,
                2,2,2
            ],
            device=DEVICE
        )

        samples = generator(
            noise,
            labels
        )

        save_image(
            samples,
            os.path.join(
                GENERATED_DIR,
                f"epoch_{epoch+1}.png"
            ),
            normalize=True,
            nrow=3
        )

    log(
        epoch + 1,
        g_running / len(loader),
        d_running / len(loader)
    )

torch.save(
    generator.state_dict(),
    os.path.join(
        CHECKPOINT_DIR,
        "generator_final.pth"
    )
)

torch.save(
    discriminator.state_dict(),
    os.path.join(
        CHECKPOINT_DIR,
        "discriminator_final.pth"
    )
)

print("\nTraining Finished Successfully!")