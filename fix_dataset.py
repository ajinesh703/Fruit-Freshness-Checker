import os
import shutil

DATASET_PATH = "dataset"

train_path = os.path.join(DATASET_PATH, "train")
val_path = os.path.join(DATASET_PATH, "validation")

# Final folders
fresh_path = os.path.join(DATASET_PATH, "fresh")
rotten_path = os.path.join(DATASET_PATH, "rotten")

os.makedirs(fresh_path, exist_ok=True)
os.makedirs(rotten_path, exist_ok=True)

def move_images(source_folder):
    if not os.path.exists(source_folder):
        return
    
    for class_name in ["fresh", "rotten"]:
        class_folder = os.path.join(source_folder, class_name)
        if os.path.exists(class_folder):
            for file in os.listdir(class_folder):
                src_file = os.path.join(class_folder, file)
                if class_name == "fresh":
                    dst_file = os.path.join(fresh_path, file)
                else:
                    dst_file = os.path.join(rotten_path, file)
                
                shutil.move(src_file, dst_file)

# Move images from train and validation
move_images(train_path)
move_images(val_path)

# Remove old folders
if os.path.exists(train_path):
    shutil.rmtree(train_path)

if os.path.exists(val_path):
    shutil.rmtree(val_path)

print("✅ Dataset structure fixed successfully!")