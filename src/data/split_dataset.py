from pathlib import Path
import random
import shutil


# Reproducibility
SEED = 42

# Source dataset
SOURCE_DIR = Path("data/processed/cats_dogs_5000")

# Destination directory
OUTPUT_DIR = Path("data/processed/cats_dogs_5000_split")

# Split ratios
TRAIN_RATIO = 0.80
VAL_RATIO = 0.10
TEST_RATIO = 0.10


def split_class(class_name):
    source_class_dir = SOURCE_DIR / class_name

    images = [
        image_path
        for image_path in source_class_dir.iterdir()
        if image_path.is_file()
    ]

    random.shuffle(images)

    total_images = len(images)

    train_count = int(total_images * TRAIN_RATIO)
    val_count = int(total_images * VAL_RATIO)

    train_images = images[:train_count]
    val_images = images[train_count:train_count + val_count]
    test_images = images[train_count + val_count:]

    splits = {
        "train": train_images,
        "val": val_images,
        "test": test_images,
    }

    for split_name, split_images in splits.items():

        destination_dir = OUTPUT_DIR / split_name / class_name
        destination_dir.mkdir(parents=True, exist_ok=True)

        for image_path in split_images:
            shutil.copy2(
                image_path,
                destination_dir / image_path.name
            )

        print(
            f"{class_name} - {split_name}: "
            f"{len(split_images)} images"
        )


def main():
    random.seed(SEED)

    for class_name in ["Cat", "Dog"]:
        split_class(class_name)

    print("\nDataset split completed.")


if __name__ == "__main__":
    main()