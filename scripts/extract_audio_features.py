import os
import subprocess
import librosa
import numpy as np

VIDEO_ROOT = "data/raw_videos"
OUT_ROOT = "data/audio_features"
os.makedirs(OUT_ROOT, exist_ok=True)

def extract_audio_features(video_path, out_path):
    # Use unique temp file to avoid collisions/locks
    temp_wav = f"temp_{os.path.basename(out_path)}.wav"

    # 1. Extract audio from video using ffmpeg
    subprocess.call([
        "ffmpeg", "-y",
        "-i", video_path,
        "-ar", "16000",
        "-ac", "1",
        "-loglevel", "error", # Reduce output
        temp_wav
    ], stderr=subprocess.DEVNULL) # Hide ffmpeg output

    try:
        # 2. Load audio
        if not os.path.exists(temp_wav):
            return # Skip if ffmpeg failed
            
        audio, sr = librosa.load(temp_wav, sr=16000)

        # 3. Compute Mel spectrogram
        # Wav2Lip standard parameters
        mel = librosa.feature.melspectrogram(
            y=audio,
            sr=sr,
            n_fft=800,
            hop_length=200,
            win_length=800,
            n_mels=80,
            fmin=55,
            fmax=7600
        )
        
        # Log scaling (Wav2Lip style)
        mel = np.log(mel + 1e-9)
        mel = mel.T  # (frames, 80)

        np.save(out_path, mel)
    except Exception as e:
        print(f"Error processing {video_path}: {e}")
    finally:
        # Cleanup
        if os.path.exists(temp_wav):
            os.remove(temp_wav)


if __name__ == "__main__":
    from tqdm import tqdm
    
    # Walk through logical structure
    speakers = sorted(os.listdir(VIDEO_ROOT))

    for speaker in tqdm(speakers, desc="Speakers"):
        speaker_dir = os.path.join(VIDEO_ROOT, speaker)

        if not os.path.isdir(speaker_dir):
            continue

        videos = sorted(os.listdir(speaker_dir))
        for video in tqdm(videos, desc=f"Processing {speaker}", leave=False):
            if not video.lower().endswith(".mpg"):
                continue

            video_path = os.path.join(speaker_dir, video)
            name = f"{speaker}_{video.split('.')[0]}"
            out_path = os.path.join(OUT_ROOT, f"{name}.npy")

            # if os.path.exists(out_path):
            #     continue

            extract_audio_features(video_path, out_path)
            
    print("\n✅ Audio feature extraction complete!")
