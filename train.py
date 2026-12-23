import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os


class Cnnmodel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, 3)
        self.conv2 = nn.Conv2d(3, 9, 3)
        self.conv3 = nn.Conv2d(9, 18, 3)
        self.fc1   = nn.Linear(18 * 26 * 26, 36)
        self.fc2   = nn.Linear(36, 3)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


print("Downloading dataset...")
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5],
                         [0.5, 0.5, 0.5])
])

url = "https://storage.googleapis.com/download.tensorflow.org/data/rps.zip"
import urllib.request, zipfile

os.makedirs("data", exist_ok=True)
if not os.path.exists("data/rps"):
    print("Downloading rock-paper-scissors dataset...")
    urllib.request.urlretrieve(url, "data/rps.zip")
    print("Extracting...")
    with zipfile.ZipFile("data/rps.zip", "r") as z:
        z.extractall("data/rps")
    print("Done!")

train_data = datasets.ImageFolder("data/rps/rps", transform=transform)
loader     = DataLoader(train_data, batch_size=32, shuffle=True)
CLASS_NAMES = train_data.classes
print(f"Classes: {CLASS_NAMES}")
print(f"Total images: {len(train_data)}")


model     = Cnnmodel()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

for epoch in range(10):
    model.train()
    total_loss, correct = 0.0, 0
    for imgs, labels in loader:
        optimizer.zero_grad()
        outputs = model(imgs)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (outputs.argmax(1) == labels).sum().item()

    acc = correct / len(train_data) * 100
    print(f"Epoch {epoch+1}/10 — loss: {total_loss/len(loader):.4f}  acc: {acc:.1f}%")

torch.save({
    "model_state": model.state_dict(),
    "class_names": CLASS_NAMES
}, "gesture_model.pth")
print("Saved gesture_model.pth — training complete!")