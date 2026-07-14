import os
import imageio.v2 as imageio

folder = "outputs/generated_shapes"

images = []

files = sorted(os.listdir(folder))

for file in files:

    if file.endswith(".png"):

        images.append(
            imageio.imread(
                os.path.join(folder, file)
            )
        )

imageio.mimsave(
    "outputs/generated_shapes/training.gif",
    images,
    fps=2
)

print("GIF Saved Successfully")