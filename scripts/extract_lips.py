import cv2
import os
from tqdm import tqdm

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

class SmoothBox:
    def __init__(self, alpha=0.6):
        self.box = None
        self.alpha = alpha
    
    def update(self, new_box):
        if self.box is None:
            self.box = list(new_box)
        else:
            # Smooth each coordinate
            for i in range(4):
                self.box[i] = self.alpha * new_box[i] + (1 - self.alpha) * self.box[i]
        return [int(x) for x in self.box]

def process_video(video_path, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ Failed to open {video_path}")
        return

    smoother = SmoothBox(alpha=0.6)
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

        found_face = False
        if len(faces) > 0:
            # Use the first/largest detected face
            # Sort by area just in case
            (x, y, w, h) = max(faces, key=lambda f: f[2] * f[3])
            smoothed_box = smoother.update([x, y, w, h])
            found_face = True
        elif smoother.box is not None:
             # Use last known
             smoothed_box = [int(v) for v in smoother.box]
             found_face = True
        else:
             smoothed_box = None

        if not found_face or smoothed_box is None:
            frame_idx += 1
            continue
            
        (x, y, w, h) = smoothed_box

        # Square Mouth Crop (Better for resolution)
        # Center of mouth is roughly at y + 0.75h, x + 0.5w
        center_x = x + w // 2
        center_y = y + int(0.75 * h)
        
        # Determine size (pick a size that covers the mouth, e.g., 0.5h)
        crop_size = int(0.5 * h)
        half_size = crop_size // 2
        
        # Coords
        y1 = center_y - half_size
        y2 = center_y + half_size
        x1 = center_x - half_size
        x2 = center_x + half_size
        
        # Boundary checks
        if y1 < 0: y1 = 0; y2 = crop_size
        if x1 < 0: x1 = 0; x2 = crop_size
        if y2 > frame.shape[0]: 
            y2 = frame.shape[0]
            y1 = y2 - crop_size
            if y1 < 0: y1=0 # Fallback
        if x2 > frame.shape[1]: 
            x2 = frame.shape[1]
            x1 = x2 - crop_size
            if x1 < 0: x1=0

        mouth = frame[y1:y2, x1:x2]

        if mouth.size == 0 or mouth.shape[0] != mouth.shape[1]:
             # Skip if we couldn't get a square crop (edge case) or empty
             frame_idx += 1
             continue

        mouth = cv2.resize(mouth, (96, 96))
        
        # Save as png (frame_0001.png)
        save_path = os.path.join(output_dir, f"frame_{frame_idx:04d}.png")
        cv2.imwrite(save_path, mouth)
        
        frame_idx += 1
        
    cap.release()

if __name__ == "__main__":
    video_root = "data/raw_videos"
    lips_root = "data/lips"

    os.makedirs(lips_root, exist_ok=True)

    # Walk through logical structure
    speakers = sorted(os.listdir(video_root))
    
    # Use tqdm for progress
    for speaker in tqdm(speakers, desc="Speakers"):
        speaker_dir = os.path.join(video_root, speaker)
        if not os.path.isdir(speaker_dir):
            continue
            
        videos = sorted(os.listdir(speaker_dir))
        for video_file in tqdm(videos, desc=f"Processing {speaker}", leave=False):
            if not video_file.endswith(".mpg"):
                continue
                
            video_path = os.path.join(speaker_dir, video_file)
            
            # Output: data/lips/s1_video1
            video_name = video_file.split(".")[0]
            output_dir = os.path.join(lips_root, f"{speaker}_{video_name}")
            
            # Skip if already processed (optimization for resuming)
            if os.path.exists(output_dir) and len(os.listdir(output_dir)) > 50:
                continue
                
            process_video(video_path, output_dir)
            
    print("\n✅ Lip extraction complete!")
