import os, sys, cv2, argparse, torch, subprocess
import librosa
import numpy as np
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from models.lipsync_generator import LipSyncGenerator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FPS = 25
MEL_STEP_SIZE = 16
HOP_LENGTH = 200
SR = 16000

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

def generate(image_path, audio_path, checkpoint_path, output_path):
    # 1. Load Model
    model = LipSyncGenerator().to(DEVICE)
    load_checkpoint(model, checkpoint_path)
    model.eval()

    # 2. Process Audio
    full_audio, sr = librosa.load(audio_path, sr=SR)
    

    mel = librosa.feature.melspectrogram(y=full_audio, sr=sr, n_fft=800, hop_length=HOP_LENGTH,
                                         win_length=800, n_mels=80, fmin=55, fmax=7600)
    mel = np.log(mel + 1e-9) # (80, T)
    mel = mel.T # (T, 80)
    
    total_frames = int(len(full_audio) / SR * FPS)
    
    # 3. Process Image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    # Face Detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) > 0:
        # Pick largest face
        (x, y, w, h) = max(faces, key=lambda f: f[2]*f[3])
        print(f"Face detected: {x}, {y}, {w}, {h}")
        
        # Make square crop
        center_x = x + w // 2
        center_y = y + h // 2
        max_dim = max(w, h)
        # Pad slightly?
        max_dim = int(max_dim * 1.2) # Optional padding
        
        crop_x1 = max(0, center_x - max_dim // 2)
        crop_y1 = max(0, center_y - max_dim // 2)
        crop_x2 = min(img.shape[1], crop_x1 + max_dim)
        crop_y2 = min(img.shape[0], crop_y1 + max_dim)
        
        # Adjust to be square if close to edge
        # simple crop
        face_crop = img[crop_y1:crop_y2, crop_x1:crop_x2]
        
        # Resize to 96x96 for model
        face_input = cv2.resize(face_crop, (96, 96))
        
        # Save coords for paste-back
        paste_coords = (crop_x1, crop_y1, crop_x2, crop_y2)
    else:
        print("Warning: No face detected! using full image.")
        face_input = cv2.resize(img, (96, 96))
        paste_coords = None

    img_bgr = face_input.copy()
    face_input = cv2.cvtColor(face_input, cv2.COLOR_BGR2RGB)
    
    # Prepare Reference (Static image)
    # Ref is the cropped face.
    ref = torch.from_numpy(face_input).float().permute(2, 0, 1) / 255.0 # (3, 96, 96)
    ref = ref.to(DEVICE).unsqueeze(0) # (1, 3, 96, 96)
    
    # Prepare Masked Input (Static image half-masked)
    masked = ref.clone()
    masked[:, :, 48:, :] = 0.0 # Standard half-mask
    
    # Concatenate for generator (1, 6, 96, 96)
    video_input = torch.cat([masked, ref], dim=1) 
    
    # 4. Generate Loop
    print(f"Generating {total_frames} frames...")
    
    # Output writer (Dimensions = Original Image Dimensions)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, FPS, (img.shape[1], img.shape[0]))
    
    with torch.no_grad():
        for i in tqdm(range(total_frames)):
            # Get audio window
            # Approx center of frame i in seconds
            t_center = i / FPS
            center_idx = int(t_center * SR / HOP_LENGTH)
            start_idx = center_idx - MEL_STEP_SIZE // 2
            end_idx = start_idx + MEL_STEP_SIZE
            
            if start_idx < 0 or end_idx > mel.shape[0]:
                # Pad or loop? For now, replicate edge
                if start_idx < 0:
                     msg = mel[0:MEL_STEP_SIZE] # take first window
                else:
                     msg = mel[-MEL_STEP_SIZE:] # take last window
            else:
                msg = mel[start_idx:end_idx]
                
            if msg.shape[0] != MEL_STEP_SIZE:
                 # fallback padding
                 pad = np.zeros((MEL_STEP_SIZE - msg.shape[0], 80))
                 msg = np.concatenate([msg, pad], axis=0)

            # (16, 80) -> (1, 1, 80, 16)
            audio_tensor = torch.from_numpy(msg).float().to(DEVICE).unsqueeze(0).permute(0, 2, 1).unsqueeze(1)
            
            # Forward
            pred = model(audio_tensor, video_input) # (1, 3, 96, 96)
            
            # Save
            pred = pred.squeeze(0).permute(1, 2, 0).cpu().numpy()
            pred = np.clip(pred * 255, 0, 255).astype(np.uint8)
            
            # Convert back to BGR
            pred_bgr = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)
            
            # --- Realism Enhancements ---
            
            # 1. Color Matching (Match generated face to original crop)
            # We need the original crop for reference
            if paste_coords:
                (x1, y1, x2, y2) = paste_coords
                original_crop = img[y1:y2, x1:x2]
                
                # Resize generated to match original crop size first
                # (This is needed for blending anyway)
                pred_resized = cv2.resize(pred_bgr, (x2 - x1, y2 - y1))
                
                # Simple Mean Matching in LAB color space (better than RGB)
                src_lab = cv2.cvtColor(pred_resized, cv2.COLOR_BGR2LAB).astype(np.float32)
                dst_lab = cv2.cvtColor(original_crop, cv2.COLOR_BGR2LAB).astype(np.float32)
                
                # Match L, A, B channels independently
                for c in range(3):
                    src_mean, src_std = src_lab[:,:,c].mean(), src_lab[:,:,c].std()
                    dst_mean, dst_std = dst_lab[:,:,c].mean(), dst_lab[:,:,c].std()
                    
                    # Avoid division by zero
                    if src_std < 1e-5: src_std = 1.0
                    
                    # Transfer statistics
                    src_lab[:,:,c] = ((src_lab[:,:,c] - src_mean) / src_std) * dst_std + dst_mean
                
                # Clip and convert back
                src_lab = np.clip(src_lab, 0, 255).astype(np.uint8)
                pred_matched = cv2.cvtColor(src_lab, cv2.COLOR_LAB2BGR)
                
                # 2. Sharpening (Subtle)
                # kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                # pred_sharpened = cv2.filter2D(pred_matched, -1, kernel)
                # Weighted blend for subtlety
                gaussian_blur = cv2.GaussianBlur(pred_matched, (0, 0), 3.0)
                pred_sharpened = cv2.addWeighted(pred_matched, 1.5, gaussian_blur, -0.5, 0)
                
                # 3. Soft Blending
                # Create a mask that fades out at edges
                h, w = pred_sharpened.shape[:2]
                mask = np.zeros((h, w), dtype=np.float32)
                
                # Define a center region (keep mostly opaque) and fade border
                center_x, center_y = w // 2, h // 2
                # Elliptical mask? Or just distance from center?
                # Simple rectangular fade:
                cv2.rectangle(mask, (int(0.1*w), int(0.1*h)), (int(0.9*w), int(0.9*h)), 1.0, -1)
                # Blur the mask heavily to create the fade
                mask = cv2.GaussianBlur(mask, (51, 51), 0)
                
                # Expand mask dimensions for broadcasting
                mask = np.expand_dims(mask, axis=2)
                
                # Blend: Result = Generated * Mask + Original * (1 - Mask)
                full_frame = img.copy()
                original_crop_float = original_crop.astype(np.float32)
                pred_float = pred_sharpened.astype(np.float32)
                
                blended_patch = (pred_float * mask + original_crop_float * (1.0 - mask)).astype(np.uint8)
                
                full_frame[y1:y2, x1:x2] = blended_patch
                
            else:
                # Fallback for full frame processing (no face detected)
                # Resize generated back to full size
                pred_resized = cv2.resize(pred_bgr, (img.shape[1], img.shape[0]))
                full_frame = pred_resized
            
            # Write frame
            out.write(full_frame)
            
    out.release()
    
    print(f"Adding audio to video...")
    
    # Use ffmpeg to combine video and audio
    # Rename the silent output temporarily
    temp_output = output_path.replace(".mp4", "_temp.mp4")
    if os.path.exists(output_path):
        os.replace(output_path, temp_output)
        
    cmd = [
        "ffmpeg", "-y",
        "-i", temp_output,
        "-i", audio_path,
        "-c:v", "copy",
        "-c:a", "aac",
        "-strict", "experimental",
        output_path
    ]
    
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"✅ Saved video with audio to {output_path}")
        if os.path.exists(temp_output):
            os.remove(temp_output)
    except subprocess.CalledProcessError as e:
        print(f"Error adding audio: {e}")
        # Restore original if failed
        if os.path.exists(temp_output):
             os.rename(temp_output, output_path)
    except FileNotFoundError:
        print("Error: ffmpeg not found. Please install ffmpeg to add audio.")
        if os.path.exists(temp_output):
             os.rename(temp_output, output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to input image (source face)")
    parser.add_argument("--audio", required=True, help="Path to input audio (driving speech)")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--output", required=True, help="Path to output video file")
    
    args = parser.parse_args()
    
    generate(args.image, args.audio, args.checkpoint, args.output)
