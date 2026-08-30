from pathlib import Path
from PIL import Image


DATASET_DIR = Path("data/processed/cats_dogs_5000")


def validate_images():
    invalid_images = []
    total_images = 0

    for class_name in ["Cat", "Dog"]:
        class_dir = DATASET_DIR / class_name

        for image_path in class_dir.iterdir():
            if not image_path.is_file():
                continue

            total_images += 1

            try:
                with Image.open(image_path) as image:
                    image.verify()

                # Open again because verify() invalidates the image object
                with Image.open(image_path) as image:
                    image.convert("RGB")

            except Exception as error:
                invalid_images.append(
                    (str(image_path), str(error))
                )

    print(f"Total images checked: {total_images}")
    print(f"Invalid images: {len(invalid_images)}")

    if invalid_images:
        print("\nInvalid images:")
        for image_path, error in invalid_images:
            print(f"{image_path} -> {error}")
    else:
        print("All images are valid.")


if __name__ == "__main__":
    validate_images()