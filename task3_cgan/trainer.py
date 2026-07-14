import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

from task3_cgan.config import (
    DEVICE,
    LATENT_DIM,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    BETA1,
    CHECKPOINT_DIR,
    GENERATED_DIR,
)

from task3_cgan.dataset import ShapeDataset
from task3_cgan.models.generator import Generator
from task3_cgan.models.discriminator import Discriminator
from task3_cgan.logger import create_logger, log


# --------------------------------------------------
# Create Output Folders
# --------------------------------------------------

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(GENERATED_DIR, exist_ok=True)

create_logger()

# --------------------------------------------------
# Dataset
# --------------------------------------------------

dataset = ShapeDataset()

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True
)

# --------------------------------------------------
# Models
# --------------------------------------------------

generator = Generator().to(DEVICE)
discriminator = Discriminator().to(DEVICE)

# --------------------------------------------------
# Loss
# --------------------------------------------------

criterion = nn.BCELoss()

# --------------------------------------------------
# Optimizers
# --------------------------------------------------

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

print("=" * 60)
print("Conditional GAN Training Started")
print("=" * 60)
print(f"Device      : {DEVICE}")
print(f"Dataset Size: {len(dataset)}")
print(f"Epochs      : {EPOCHS}")
print("=" * 60)

# --------------------------------------------------
# Training Loop
# --------------------------------------------------

for epoch in range(EPOCHS):

    generator.train()
    discriminator.train()

    epoch_g_loss = 0
    epoch_d_loss = 0

    progress = tqdm(loader)

    for images, labels in progress:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        batch_size = images.size(0)

        real_labels = torch.ones(batch_size, 1).to(DEVICE)
        fake_labels = torch.zeros(batch_size, 1).to(DEVICE)

        ####################################################
        # Train Generator
        ####################################################

        optimizer_G.zero_grad()

        noise = torch.randn(
            batch_size,
            LATENT_DIM,
            device=DEVICE
        )

        fake_images = generator(
            noise,
            labels
        )

        output = discriminator(
            fake_images,
            labels
        )

        g_loss = criterion(
            output,
            real_labels
        )

        g_loss.backward()

        optimizer_G.step()

        ####################################################
        # Train Discriminator
        ####################################################

        optimizer_D.zero_grad()

        real_output = discriminator(
            images,
            labels
        )

        real_loss = criterion(
            real_output,
            real_labels
        )

        fake_output = discriminator(
            fake_images.detach(),
            labels
        )

        fake_loss = criterion(
            fake_output,
            fake_labels
        )

        d_loss = (real_loss + fake_loss) / 2

        d_loss.backward()

        optimizer_D.step()

        epoch_g_loss += g_loss.item()
        epoch_d_loss += d_loss.item()

        progress.set_description(
            f"Epoch [{epoch+1}/{EPOCHS}]"
        )

        progress.set_postfix(
            G_Loss=f"{g_loss.item():.4f}",
            D_Loss=f"{d_loss.item():.4f}"
        )

    ####################################################
    # Average Loss
    ####################################################

    avg_g_loss = epoch_g_loss / len(loader)
    avg_d_loss = epoch_d_loss / len(loader)

    ####################################################
    # Save Generated Samples
    ####################################################

    generator.eval()

    with torch.no_grad():

        sample_noise = torch.randn(
            9,
            LATENT_DIM,
            device=DEVICE
        )

        sample_labels = torch.tensor(
            [
                0, 0, 0,
                1, 1, 1,
                2, 2, 2
            ],
            device=DEVICE
        )

        generated = generator(
            sample_noise,
            sample_labels
        )

        save_image(
            generated,
            os.path.join(
                GENERATED_DIR,
                f"epoch_{epoch+1:03d}.png"
            ),
            normalize=True,
            nrow=3
        )

    ####################################################
    # Save Log
    ####################################################

    log(
        epoch + 1,
        avg_g_loss,
        avg_d_loss
    )

    ####################################################
    # Save Checkpoint Every 10 Epochs
    ####################################################

    if (epoch + 1) % 10 == 0:

        torch.save(
            generator.state_dict(),
            os.path.join(
                CHECKPOINT_DIR,
                f"generator_epoch_{epoch+1}.pth"
            )
        )

        torch.save(
            discriminator.state_dict(),
            os.path.join(
                CHECKPOINT_DIR,
                f"discriminator_epoch_{epoch+1}.pth"
            )
        )

        print(f"\nCheckpoint Saved (Epoch {epoch+1})")

####################################################
# Save Final Models
####################################################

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

print("\n" + "=" * 60)
print("Training Completed Successfully!")
print("=" * 60)

print("\nModels Saved To:")
print(CHECKPOINT_DIR)

print("\nGenerated Images Saved To:")
print(GENERATED_DIR)