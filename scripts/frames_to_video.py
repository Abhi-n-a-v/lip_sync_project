import cv2
import os
import numpy as np

frames_dir = "output/lips"
output_video = "output/lip_sync_output.avi"
fps = 25

frames = sorted([f for f in os.listdir(frames_dir) if f.endswith(".png")])
assert len(frames) > 0, "No PNG frames found"

first = cv2.imread(os.path.join(frames_dir, frames[0]))
h, w, _ = first.shape

fourcc = cv2.VideoWriter_fourcc(*"MJPG")
video = cv2.VideoWriter(output_video, fourcc, fps, (w, h), True)

if not video.isOpened():
    raise RuntimeError("VideoWriter failed")

written = 0
for f in frames:
    img = cv2.imread(os.path.join(frames_dir, f))
    if img is None:
        continue

    # 🔥 FORCE correct type and shape
    img = img.astype("uint8")
    img = cv2.resize(img, (w, h))

    video.write(img)
    written += 1

video.release()

print("Frames written:", written)
print("Output:", output_video)
