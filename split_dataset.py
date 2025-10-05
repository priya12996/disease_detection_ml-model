
import os
import random
import shutil

ARCHIVE_DIR = "archive/PlantVillage"
DATASET_DIR = "dataset"                
TRAIN_DIR = os.path.join(DATASET_DIR, "train")
VAL_DIR = os.path.join(DATASET_DIR, "val")
VAL_SPLIT = 0.2                      

for cls in os.listdir(ARCHIVE_DIR):
    cls_path = os.path.join(ARCHIVE_DIR, cls)
    if not os.path.isdir(cls_path):
        continue  # skip if not a folder
    os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
    os.makedirs(os.path.join(VAL_DIR, cls), exist_ok=True)
for cls in os.listdir(ARCHIVE_DIR):
    cls_path = os.path.join(ARCHIVE_DIR, cls)
    if not os.path.isdir(cls_path):
        continue
    
    images = [img for img in os.listdir(cls_path) if os.path.isfile(os.path.join(cls_path, img))]
    random.shuffle(images)
    val_count = int(len(images) * VAL_SPLIT)
    
    val_images = images[:val_count]
    train_images = images[val_count:]
    

    for img in train_images:
        src = os.path.join(cls_path, img)
        dst = os.path.join(TRAIN_DIR, cls, img)
        shutil.copy(src, dst)
    
    
    for img in val_images:
        src = os.path.join(cls_path, img)
        dst = os.path.join(VAL_DIR, cls, img)
        shutil.copy(src, dst)

print("Dataset split completed successfully!")
