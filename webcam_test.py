import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
from PIL import Image

# ------------ LOAD MODEL ------------ #

checkpoint = torch.load("plant_classifier_model.pth", map_location="cpu")

class_names = checkpoint["classes"]
NUM_CLASSES = len(class_names)

model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
model.load_state_dict(checkpoint["model"])
model.eval()

print("Loaded model with classes:", class_names)

# ------------ IMAGE TRANSFORM ------------ #

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ------------ WEBCAM LOOP ------------ #

cap = cv2.VideoCapture(0)

print("Press Q to quit")

while True:

    ret, frame = cap.read()
    if not ret:
        break

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(img)

    x = transform(pil).unsqueeze(0)

    with torch.no_grad():
        out = model(x)
        probs = torch.softmax(out, dim=1)[0]

    # ---- TOP 3 ----
    top3 = torch.topk(probs, 3)

    lines = []
    for i in range(3):
        name = class_names[top3.indices[i]]
        p = top3.values[i].item() * 100
        lines.append(f"{name}: {p:.1f}%")

    text = " | ".join(lines)

    cv2.putText(
        frame,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
    )

    cv2.imshow("Plant Classifier", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
