import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os

class Mymodel(nn.Module):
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
        x = torch.flatten(x, start_dim = 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
checkpoint = torch.load(os.path.join(BASE_DIR, "gesture_model.pth"), map_location="cpu")
CLASS_NAMES = checkpoint["class_names"]  

model = Mymodel()
model.load_state_dict(checkpoint["model_state"])
model.eval()                             
print(f"Model loaded. Classes: {CLASS_NAMES}")
      
def preprocess_frame(frame):
    img = cv2.resize(frame, (224, 224))        
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   
    img = img.astype(np.float32) / 255.0         
    img = np.transpose(img, (2, 0, 1))          
    img = torch.tensor(img).unsqueeze(0)       
    return img


cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Camera is not detected")
    input("Tap enter to exit: ")
    exit()

print("Press 0 to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Technical Issues")
        break

    input_tensor = preprocess_frame(frame)
    with torch.no_grad():                      
        outputs     = model(input_tensor)
        probs       = F.softmax(outputs,1)[0]
        pred_idx    = probs.argmax().item()
        pred_label  = CLASS_NAMES[pred_idx]
        confidence  = probs[pred_idx].item() * 100

    label_text = f"{pred_label.upper()}  {confidence:.1f}%"
    cv2.putText(frame, label_text, (20, 50),
    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 200, 100), 3)

    cv2.imshow("Aizen Activates Webcam — Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('0'):
        break

cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)
print("Camera closed:", not cap.isOpened())