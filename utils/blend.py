import cv2
import numpy as np

def alpha_blend(frame, patch, mask):
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    mask = mask.astype(float) / 255.0
    mask = np.expand_dims(mask, axis=2)

    return (frame * (1 - mask) + patch * mask).astype(np.uint8)
