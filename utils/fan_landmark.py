import cv2
import numpy as np
import face_alignment
import torch

fa = face_alignment.FaceAlignment(
    face_alignment.LandmarksType.TWO_D,
    device='cuda' if torch.cuda.is_available() else 'cpu'
)

def get_lip_landmarks(image):
    preds = fa.get_landmarks(image)
    if preds is None:
        raise RuntimeError("No face detected")

    lm = preds[0]  # (68,2)

    upper_lip = lm[48:54]
    lower_lip = lm[54:60]

    return upper_lip.astype(int), lower_lip.astype(int)
