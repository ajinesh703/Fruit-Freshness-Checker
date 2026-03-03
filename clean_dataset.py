import os
import shutil

dataset_path = "dataset"

folders_to_merge = {
    "fresh banana": "fresh",
    "rotten banana": "rotten"
}

for source, target in folders_to_merge.items():
    source_path = os.path.join(dataset_path, source)
    target_path = os.path.join(dataset_path, target)

    if os.path.exists(source_path):
        os.makedirs(target_path, exist_ok=True)

        for file in os.listdir(source_path):
            shutil.move(
                os.path.join(source_path, file),
                os.path.join(target_path, file)
            )

        shutil.rmtree(source_path)

print("Dataset cleaned successfully!")