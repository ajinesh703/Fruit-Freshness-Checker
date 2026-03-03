import os
import shutil
import random

# Original dataset folder
base_dir = "dataset"

# New folders
train_dir = os.path.join(base_dir, "train")
val_dir = os.path.join(base_dir, "validation")

# Create train and validation folders
os.makedirs(train_dir, exist_ok=True)
os.makedirs(val_dir, exist_ok=True)

# Loop through each class folder
for folder in os.listdir(base_dir):
    folder_path = os.path.join(base_dir, folder)

    # Skip train and validation folders if already exist
    if folder in ["train", "validation"]:
        continue

    if os.path.isdir(folder_path):
        images = os.listdir(folder_path)
        random.shuffle(images)

        split_index = int(0.8 * len(images))

        train_images = images[:split_index]
        val_images = images[split_index:]

        # Create class folders inside train & validation
        os.makedirs(os.path.join(train_dir, folder), exist_ok=True)
        os.makedirs(os.path.join(val_dir, folder), exist_ok=True)

        # Move images
        for img in train_images:
            shutil.move(
                os.path.join(folder_path, img),
                os.path.join(train_dir, folder, img)
            )

        for img in val_images:
            shutil.move(
                os.path.join(folder_path, img),
                os.path.join(val_dir, folder, img)
            )

        # Remove empty original folder
        os.rmdir(folder_path)

print("Dataset split completed successfully!")