import matplotlib.pyplot as plt

from task6_complete_pipeline.pipeline import TextToImagePipeline


def main():

    print("=" * 60)
    print("TEXT TO IMAGE GENERATION PIPELINE")
    print("=" * 60)

    print("\nAvailable Shapes:")
    print("- Circle")
    print("- Square")
    print("- Triangle")

    pipeline = TextToImagePipeline()

    while True:

        prompt = input("\nEnter Prompt (q to quit): ")

        if prompt.lower() == "q":
            print("\nExiting...")
            break

        image, shape, score = pipeline.generate(prompt)

        print(f"\nDetected Shape : {shape}")
        print(f"Similarity     : {score:.4f}")

        plt.figure(figsize=(5,5))

        plt.imshow(
            image.squeeze(),
            cmap="gray"
        )

        plt.title(
            f"Generated {shape}"
        )

        plt.axis("off")

        plt.show()


if __name__ == "__main__":
    main()