import cv2
import torch
import numpy as np
from models.mouth_interior_net import MouthInteriorNet

def synthesize_mouth(frame, mouth_box, audio_feat, model, device):
    x1, y1, x2, y2 = mouth_box

    roi = frame[y1:y2, x1:x2]
    roi_resized = cv2.resize(roi, (96, 96))
    img = torch.tensor(roi_resized).permute(2,0,1).unsqueeze(0).float()/255
    aud = torch.tensor(audio_feat).unsqueeze(0).float()

    with torch.no_grad():
        pred = model(img.to(device), aud.to(device))[0]

    mouth = pred.permute(1,2,0).cpu().numpy()
    mouth = (mouth * 255).astype(np.uint8)
    mouth = cv2.resize(mouth, (x2-x1, y2-y1))

    alpha = np.ones((mouth.shape[0], mouth.shape[1], 1), dtype=np.float32) * 0.85
    frame[y1:y2, x1:x2] = (
        alpha * mouth + (1-alpha) * frame[y1:y2, x1:x2]
    ).astype(np.uint8)

    return frame
