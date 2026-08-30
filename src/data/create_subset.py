from pathlib import Path
import random
import shutil


SEED = 42
IMAGES_PER_CLASS = 2500

RAW_DIR = Path("data/raw/PetImages")
SUBSET_DIR = Path("data/processed/cats_dogs_5000")


def create_subset():
    random.seed(SEED)

    for class_name in ["Cat", "Dog"]:
        source_dir = RAW_DIR / class_name
        target_dir = SUBSET_DIR / class_name

        target_dir.mkdir(parents=True, exist_ok=True)

        images = [
            path
            for path in source_dir.iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

        if len(images) < IMAGES_PER_CLASS:
            raise ValueError(
                f"Not enough images for {class_name}. "
                f"Found {len(images)}, required {IMAGES_PER_CLASS}."
            )

        selected_images = random.sample(images, IMAGES_PER_CLASS)

        for image_path in selected_images:
            shutil.copy2(
                image_path,
                target_dir / image_path.name
            )

        print(
            f"{class_name}: "
            f"{len(selected_images)} images copied"
        )


if __name__ == "__main__":
    create_subset()