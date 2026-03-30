import os
import shutil
import random

SRC = r"C:\Users\Varun Kasala\OneDrive\Desktop\plant classifier\archive\archive\plantvillage dataset\segmented"
DEST = "dataset"

CLASSES = [
    "Apple_healthy",
    "Blueberry_healthy",
    "Grape_healthy",
    "Raspberry_Healthy",
    "Tomato_healthy",
]

for c in CLASSES:
    src_dir = os.path.join(SRC, c)

    if not os.path.exists(src_dir):
        print(f"❌ Folder not found: {src_dir}")
        continue

    images = os.listdir(src_dir)
    random.shuffle(images)

    split = int(0.8 * len(images))

    train_imgs = images[:split]
    val_imgs = images[split:]

    for group, name in [(train_imgs, "train"), (val_imgs, "val")]:
        out_dir = os.path.join(DEST, name, c)
        os.makedirs(out_dir, exist_ok=True)

        for img in group:
            shutil.copy(
                os.path.join(src_dir, img),
                out_dir
            )

    print(f"✅ Done: {c}")

print("\n🎉 Dataset split completed!")
