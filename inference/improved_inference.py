import os
import sys
import cv2
import argparse
import torch
import subprocess
import numpy as np
import librosa
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.lipsync_generator import LipSyncGenerator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FPS = 25
MEL_STEP_SIZE = 16
HOP_LENGTH = 200
SR = 16000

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

def load_checkpoint(model, path):
    print(f"Loading checkpoint from {path}")
    checkpoint = torch.load(path, map_location=DEVICE)
    s = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    new_s = {}
    for k, v in s.items():
        if k.startswith("module."):
            new_s[k[7:]] = v
        else:
            new_s[k] = v
    model.load_state_dict(new_s, strict=False)
    print("Checkpoint loaded!")

def generate(input_path, audio_path, checkpoint_path, output_path, use_restoration=True, crop_mode="full"):
    # 1. Load Model
    model = LipSyncGenerator().to(DEVICE)
    load_checkpoint(model, checkpoint_path)
    model.eval()

    # 2. Process Audio
    try:
        full_audio, sr = librosa.load(audio_path, sr=SR)
    except Exception as e:
        print(f"Error loading audio: {e}")
        return
    
    # Wav2Lip mel gen
    mel = librosa.feature.melspectrogram(y=full_audio, sr=sr, n_fft=800, hop_length=HOP_LENGTH,
                                         win_length=800, n_mels=80, fmin=55, fmax=7600)
    mel = np.log(mel + 1e-9) # (80, T)
    mel = mel.T # (T, 80)
    
    # Calculate duration
    mel_len = mel.shape[0]
    total_frames = int(len(full_audio) / SR * FPS)
    
    # --- Fix Sync: Proper Padding ---
    # We need a context of MEL_STEP_SIZE (16) centered on each frame.
    # So we need 8 steps (0.1s) of padding before and after.
    pad_len = MEL_STEP_SIZE // 2
    mel = np.pad(mel, ((pad_len, pad_len), (0, 0)), mode='edge')
    
    # 3. Process Video/Image
    imgs = []
    if input_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
        img = cv2.imread(input_path)
        if img is None:
            print(f"Error: Could not read image {input_path}")
            return
        imgs = [img] * total_frames # Repeat image
    else:
        # Video input
        cap = cv2.VideoCapture(input_path)
        while True:
            ret, frame = cap.read()
            if not ret: break
            imgs.append(frame)
        cap.release()
        
        # If video is shorter than audio, loop last frame or repeat?
        # Standard: Trim or Loop. Let's Loop last frame.
        if len(imgs) < total_frames:
            imgs += [imgs[-1]] * (total_frames - len(imgs))
        else:
            imgs = imgs[:total_frames]

    # Face Detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    smoother = SmoothBox(alpha=0.6)
    
    # Prepare Output
    h, w = imgs[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    temp_video = output_path.replace(".mp4", "_raw.mp4")
    out = cv2.VideoWriter(temp_video, fourcc, FPS, (w, h))
    
    print(f"Generating {total_frames} frames with {crop_mode} crop mode...")
    
    with torch.no_grad():
        for i, img in enumerate(tqdm(imgs)):
            # Improved Sync Logic
            current_frame_mel_idx = int(i * SR / (FPS * HOP_LENGTH))
            # Center of the window in the PADDED array is at (current_frame_mel_idx + pad_len)
            start_idx = current_frame_mel_idx # Since pad_len = MEL_STEP/2, (idx + pad_len) - MEL_STEP/2 = idx
            end_idx = start_idx + MEL_STEP_SIZE
            
            if end_idx > len(mel):
                msg = mel[-MEL_STEP_SIZE:]
            else:
                msg = mel[start_idx:end_idx]


            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            # --- IMPROVEMENT: Use Smoothing & Better Crop ---
            if len(faces) > 0:
                (x, y, w, h_box) = max(faces, key=lambda f: f[2]*f[3])
                smoothed_box = smoother.update([x, y, w, h_box])
            elif smoother.box is not None:
                smoothed_box = [int(v) for v in smoother.box]
            else:
                smoothed_box = None
            
            if smoothed_box:
                (x, y, w, h_box) = smoothed_box
                
                # --- CRITICAL FIX: Smart Cropping Logic ---
                # Check crop mode. Standard Wav2Lip model expects FULL FACE (96x96).
                # Custom trained models might expect MOUTH CROP.
                
                if crop_mode == "mouth":
                    # MOUTH CROP (User's extract_lips.py logic)
                    center_x = x + w // 2
                    center_y = y + int(0.75 * h_box)
                    crop_size = int(0.5 * h_box)
                    half_size = crop_size // 2
                    
                    crop_x1 = max(0, center_x - half_size)
                    crop_y1 = max(0, center_y - half_size)
                    crop_x2 = min(img.shape[1], crop_x1 + crop_size)
                    crop_y2 = min(img.shape[0], crop_y1 + crop_size)
                else:
                    # FULL FACE (Standard Wav2Lip Logic)
                    # We take the detected box + a little padding
                    # Standard usually just takes the box.
                    pad = int(0.05 * h_box) # Slight padding
                    crop_x1 = max(0, x - pad)
                    crop_y1 = max(0, y - pad)
                    crop_x2 = min(img.shape[1], x + w + pad)
                    crop_y2 = min(img.shape[0], y + h_box + pad)

                # Boundary checks for crops
                crop_x1 = max(0, crop_x1)
                crop_y1 = max(0, crop_y1)
                crop_x2 = min(img.shape[1], crop_x2)
                crop_y2 = min(img.shape[0], crop_y2)

                face_crop = img[crop_y1:crop_y2, crop_x1:crop_x2]
                
                if face_crop.size == 0 or face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
                    out.write(img)
                    continue

                # Resize to 96x96 for model
                face_input = cv2.resize(face_crop, (96, 96))
                
                # Prepare Inputs
                face_rgb = cv2.cvtColor(face_input, cv2.COLOR_BGR2RGB)
                ref = torch.from_numpy(face_rgb).float().permute(2, 0, 1) / 255.0 # (3, 96, 96)
                ref = ref.to(DEVICE).unsqueeze(0)
                
                masked = ref.clone()
                masked[:, :, 48:, :] = 0.0 # Mask lower half
                
                video_input = torch.cat([masked, ref], dim=1) # (1, 6, 96, 96)
                audio_tensor = torch.from_numpy(msg).float().to(DEVICE).unsqueeze(0).permute(0, 2, 1).unsqueeze(1)
                
                # Inference
                pred = model(audio_tensor, video_input)
                
                pred = pred.squeeze(0).permute(1, 2, 0).cpu().numpy()
                pred = np.clip(pred * 255, 0, 255).astype(np.uint8)
                pred_bgr = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)
                
                # --- Post-Process: Color Match & Blend ---
                 
                # Resize to target crop size
                target_h = crop_y2 - crop_y1
                target_w = crop_x2 - crop_x1
                pred_resized = cv2.resize(pred_bgr, (target_w, target_h))
                
                # Color Match (Simple Mean/Std)
                # Use LAB for better result
                src_lab = cv2.cvtColor(pred_resized, cv2.COLOR_BGR2LAB).astype(np.float32)
                dst_lab = cv2.cvtColor(face_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
                
                for c in range(3):
                    src_mean, src_std = src_lab[:,:,c].mean(), src_lab[:,:,c].std()
                    dst_mean, dst_std = dst_lab[:,:,c].mean(), dst_lab[:,:,c].std()
                    if src_std < 1e-5: src_std = 1.0
                    src_lab[:,:,c] = ((src_lab[:,:,c] - src_mean) / src_std) * dst_std + dst_mean
                
                src_lab = np.clip(src_lab, 0, 255).astype(np.uint8)
                pred_matched = cv2.cvtColor(src_lab, cv2.COLOR_LAB2BGR)
                
                # Soft Blend Mask (Feathered Rectangle)
                # Since we don't have landmarks, we use a generous feathered rect
                mask = np.zeros((target_h, target_w), dtype=np.float32)
                # Keep center 80% opaque, fade outer 10%
                cv2.rectangle(mask, (int(0.1*target_w), int(0.1*target_h)), 
                              (int(0.9*target_w), int(0.9*target_h)), 1.0, -1)
                mask = cv2.GaussianBlur(mask, (21, 21), 0) # Smooth edges
                mask = np.expand_dims(mask, 2)
                
                # Blend
                blended = (pred_matched.astype(np.float32) * mask + 
                           face_crop.astype(np.float32) * (1.0 - mask)).astype(np.uint8)
                
                full_frame = img.copy()
                full_frame[crop_y1:crop_y2, crop_x1:crop_x2] = blended
                out.write(full_frame)
                
            else:
                # No face found, write original
                out.write(img)
                
    out.release()
    
    # 4. Add Audio
    print("Merging audio...")
    final_output = output_path
    
    # ffmpeg merge
    cmd = [
        "ffmpeg", "-y",
        "-i", temp_video,
        "-i", audio_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-strict", "experimental",
        final_output
    ]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    
    if os.path.exists(temp_video):
        os.remove(temp_video)
        
    print(f"✅ Saved initial result to {final_output}")
    
    # 5. Restoration (Optional)
    if use_restoration:
        print("\n--- Running Face Restoration (GFPGAN) ---")
        # Check if restore_face.py exists
        restore_script = os.path.join(PROJECT_ROOT, "scripts", "restore_face.py")
        if os.path.exists(restore_script):
            restored_output = output_path.replace(".mp4", "_restored.mp4")
            try:
                subprocess.run([sys.executable, restore_script, "--input", final_output, "--output", restored_output], check=True)
                print(f"\n✨ Final Quality Enhanced Video: {restored_output}")
            except Exception as e:
                print(f"Restoration failed: {e}")
        else:
            print("restore_face.py not found, skipping restoration.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Input video or image path")
    parser.add_argument("--audio", required=True, help="Input audio path")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint")
    parser.add_argument("--output", required=True, help="Output video path")
    parser.add_argument("--restore", action="store_true", help="Run face restoration automatically")
    parser.add_argument("--crop-mode", choices=["full", "mouth"], default="full", help="Method to crop face (full=Wav2Lip standard, mouth=Zoomed in)")
    
    args = parser.parse_args()
    
    generate(args.image, args.audio, args.checkpoint, args.output, args.restore, args.crop_mode)
