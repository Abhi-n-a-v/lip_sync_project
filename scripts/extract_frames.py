import cv2
import os
import numpy as np
from tqdm import tqdm

# Load Haar cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

def extract_frames(video_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return

    frame_id = 0
    # Simple smoothing
    last_box = None
    alpha = 0.7

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        box = None
        if len(faces) > 0:
            # Pick largest
            box = max(faces, key=lambda f: f[2] * f[3])
        
        if box is not None:
            if last_box is not None:
                # Smooth
                box = [
                    int(alpha * box[i] + (1 - alpha) * last_box[i])
                    for i in range(4)
                ]
            last_box = box
        elif last_box is not None:
             # Use last known
             box = last_box
        else:
             # No face found, skip or use center crop? 
             # Skip to avoid garbage data
             frame_id += 1
             continue
             
        # Extract Face Crop
        x, y, w, h = box
        
        # Add some padding to include chin/forehead (Wav2Lip needs full face context)
        # 0.1 padding on each side
        pad_w = int(0.1 * w)
        pad_h = int(0.1 * h)
        
        x1 = max(0, x - pad_w)
        y1 = max(0, y - pad_h)
        x2 = min(frame.shape[1], x + w + pad_w)
        y2 = min(frame.shape[0], y + h + pad_h)
        
        face = frame[y1:y2, x1:x2]
        
        # Resize to 96x96
        try:
            face = cv2.resize(face, (96, 96))
        except:
            continue
            
        # Save
        filename = f"{frame_id:04d}.png"
        cv2.imwrite(os.path.join(output_dir, filename), face)
        frame_id += 1
        
    cap.release()

if __name__ == "__main__":
    base_dir = "data/raw_videos"
    output_base = "data/frames"
    
    if not os.path.exists(base_dir):
        print("No raw videos found.")
        exit()

    speakers = sorted(os.listdir(base_dir))
    
    # Process all videos
    for speaker in tqdm(speakers, desc="Speakers"):
        speaker_dir = os.path.join(base_dir, speaker)
        if not os.path.isdir(speaker_dir): continue
            
        for video in tqdm(os.listdir(speaker_dir), leave=False):
            if not video.lower().endswith(".mpg"): continue
            
            video_path = os.path.join(speaker_dir, video)
            video_name = video.split(".")[0]
            out_dir = os.path.join(output_base, f"{speaker}_{video_name}")
            
            # Skip if already done (check 1 file)
            # if os.path.exists(out_dir) and len(os.listdir(out_dir)) > 10:
            #    continue
            
            extract_frames(video_path, out_dir)
            
    print("✅ Face extraction complete. Images saved to data/frames")
