import argparse
import cv2
import os
import sys
import subprocess
from tqdm import tqdm

def restore_face(input_path, output_path):
    # Check for GFPGAN
    try:
        from gfpgan import GFPGANer
        HAS_GFPGAN = True
    except ImportError:
        print("\n⚠️ GFPGAN library is missing or incompatible.")
        print("Falling back to OpenCV-based enhancement (CLAHE + Sharpening)...")
        HAS_GFPGAN = False
    except Exception as e:
         print(f"\n⚠️ Error importing GFPGAN: {e}")
         print("Falling back to OpenCV-based enhancement...")
         HAS_GFPGAN = False

    # Standard OpenCV enhancement function
    def apply_opencv_enhancement(img):
        # 1. CLAHE
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        img_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        # 2. Faster: Sharpen
        gaussian = cv2.GaussianBlur(img_clahe, (0, 0), 3.0)
        sharp = cv2.addWeighted(img_clahe, 1.5, gaussian, -0.5, 0)
        return sharp

    restorer = None
    if HAS_GFPGAN:
        print(f"Initializing GFPGAN for: {input_path}")
        print("Note: First run will download weights (~300MB), please wait...")
        # Initialize GFPGAN (Auto-downloads weights)
        try:
            restorer = GFPGANer(
                model_path='https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth',
                upscale=1,
                arch='clean',
                channel_multiplier=2,
                bg_upsampler=None
            )
        except Exception as e:
            print(f"Error initializing GFPGAN: {e}")
            HAS_GFPGAN = False

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {input_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Temp output (silent)
    temp_output = output_path.replace(".mp4", "_temp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))

    print(f"Restoring {total_frames} frames...")
    
    for _ in tqdm(range(total_frames)):
        ret, frame = cap.read()
        if not ret:
            break

        if HAS_GFPGAN and restorer is not None:
            try:
                # GFPGAN Inference
                _, _, restored_img = restorer.enhance(
                    frame,
                    has_aligned=False,
                    only_center_face=False,
                    paste_back=True
                )
            except Exception:
                # Fallback per frame if it fails
                restored_img = apply_opencv_enhancement(frame)
        else:
            restored_img = apply_opencv_enhancement(frame)

        out.write(restored_img)

    cap.release()
    out.release()

    # Merge Audio from Original
    print("Merging audio...")
    final_audio = output_path
    
    # Check if we should overwrite
    if os.path.exists(output_path):
        os.remove(output_path)

    cmd = [
        "ffmpeg", "-y",
        "-i", temp_output,
        "-i", input_path,
        "-map", "0:v",
        "-map", "1:a",
        "-c:v", "copy",
        "-c:a", "copy",
        "-shortest",
        output_path
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"✅ Saved restored video to {output_path}")
        if os.path.exists(temp_output):
            os.remove(temp_output)
    except subprocess.CalledProcessError as e:
        print(f"⚠️ Error merging audio.")
        if e.stderr:
            print(f"Details: {e.stderr.decode('utf-8', errors='ignore')}")
        
        print("Saving silent video instead.")
        if os.path.exists(temp_output):
            os.rename(temp_output, output_path)
    except FileNotFoundError:
        print("⚠️ ffmpeg not found. Saving silent video.")
        if os.path.exists(temp_output):
            os.rename(temp_output, output_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input video")
    parser.add_argument("--output", required=True, help="Path to output video")
    args = parser.parse_args()

    restore_face(args.input, args.output)
