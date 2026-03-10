import cv2
import numpy as np
import argparse
import subprocess
import os
from tqdm import tqdm

def apply_enhancements(img):
    # 1. CLAHE (Contrast Limited Adaptive Histogram Equalization)
    # Improves local contrast to make textures pop
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Clip limit 2.0 is subtle, 3-4 is strong.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    
    lab = cv2.merge((l, a, b))
    img_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    
    # 2. Detail Enhancement (Edge preserving filter)
    # This sharpens edges while keeping skin relatively smooth
    # sigma_s coordinates smoothing, sigma_r colors smoothing
    enhanced = cv2.detailEnhance(img_clahe, sigma_s=10, sigma_r=0.15)
    
    # 3. Subtle Sharpening (Unsharp Mask)
    gaussian = cv2.GaussianBlur(enhanced, (0, 0), 3.0)
    sharp = cv2.addWeighted(enhanced, 1.5, gaussian, -0.5, 0)
    
    return sharp

def enhance_video(input_path, output_path):
    print(f"Processing {input_path}...")
    
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {input_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Temp output
    temp_output = output_path.replace(".mp4", "_temp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(temp_output, fourcc, fps, (width, height))

    print(f"Enhancing {total_frames} frames using Computer Vision techniques...")
    print("(No AI models required)")
    
    for _ in tqdm(range(total_frames)):
        ret, frame = cap.read()
        if not ret:
            break

        enhanced_frame = apply_enhancements(frame)
        out.write(enhanced_frame)

    cap.release()
    out.release()

    # Merge Audio
    print("Merging audio...")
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
        print(f"✅ Saved enhanced video to {output_path}")
        if os.path.exists(temp_output):
            os.remove(temp_output)
    except subprocess.CalledProcessError:
        print("⚠️ Error merging audio. Saving silent video.")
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

    enhance_video(args.input, args.output)
