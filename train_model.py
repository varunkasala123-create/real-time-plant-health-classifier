import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from tqdm import tqdm

# ---------------- CONFIG ---------------- #

DATA_DIR = "dataset"
BATCH_SIZE = 32
EPOCHS = 8
LR = 0.0003
IMG_SIZE = 224

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)

# ---------------- TRANSFORMS ---------------- #

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
])

val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
])

# ---------------- DATA ---------------- #

train_ds = datasets.ImageFolder(f"{DATA_DIR}/train", transform=train_tf)
val_ds = datasets.ImageFolder(f"{DATA_DIR}/val", transform=val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

class_names = train_ds.classes
NUM_CLASSES = len(class_names)

print("Classes:", class_names)

# ---------------- MODEL ---------------- #

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)

# ---------------- TRAIN LOOP ---------------- #

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch+1}/{EPOCHS}")

    # ---- TRAIN ---- #
    model.train()
    train_loss = 0
    correct = 0

    for imgs, labels in tqdm(train_loader):
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        preds = model(imgs)
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        correct += (preds.argmax(1) == labels).sum().item()

    train_acc = correct / len(train_ds)

    # ---- VALIDATE ---- #
    model.eval()
    val_correct = 0

    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            preds = model(imgs)
            val_correct += (preds.argmax(1) == labels).sum().item()

    val_acc = val_correct / len(val_ds)

    print(f"Train Acc: {train_acc:.3f} | Val Acc: {val_acc:.3f}")

# ---------------- SAVE ---------------- #

torch.save({
    "model": model.state_dict(),
    "classes": class_names
}, "plant_classifier_model.pth")

print("\n💾 Model saved as plant_classifier_model.pth")
