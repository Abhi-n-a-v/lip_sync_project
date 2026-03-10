import os
import cv2
import numpy as np
import random
import torch
from torch.utils.data import Dataset

class LipSyncDataset(Dataset):
    def __init__(self, root="data", split="train"):
        self.img_root = os.path.join(root, "frames")
        self.audio_root = os.path.join(root, "audio_features")
        self.samples = []
        
       
        self.mel_step_size = 16
        self.fps = 25
        self.sr = 16000
        self.hop_length = 200 # Must match audio extraction

        valid_videos = [v for v in os.listdir(self.img_root) if os.path.isdir(os.path.join(self.img_root, v))]

        for vid in valid_videos:
            vdir = os.path.join(self.img_root, vid)
            apath = os.path.join(self.audio_root, f"{vid}.npy")
            
            if not os.path.exists(apath):
                continue
                
            frames = sorted([f for f in os.listdir(vdir) if f.endswith(".png")])
            if len(frames) == 0:
                continue
                
            mel = np.load(apath) # (T_mel, 80)
            mel_len = mel.shape[0]
            
            for i in range(len(frames)):
                # Calculate required mel window
                # Center time (seconds)
                t = i / self.fps 
                center_idx = int(t * self.sr / self.hop_length)
                start_idx = center_idx - (self.mel_step_size // 2)
                end_idx = start_idx + self.mel_step_size
                
                if start_idx >= 0 and end_idx <= mel_len:
                    self.samples.append((vdir, frames, apath, i))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        vdir, frames, mel_path, frame_idx = self.samples[idx]
        
        # 1. Load Ground Truth Frame
        img_name = frames[frame_idx]
        img_path = os.path.join(vdir, img_name)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (96, 96))
        
        # 2. Convert to torch
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0 # (3, 96, 96)
        
        # 3. Create Masked Input (lower half masked)
        masked = img_tensor.clone()
        masked[:, 48:, :] = 0.0
        
        # 4. Load Reference Frame (Random from same video)
        ref_idx = random.randint(0, len(frames) - 1)
        ref_name = frames[ref_idx]
        ref_path = os.path.join(vdir, ref_name)
        ref_img = cv2.imread(ref_path)
        ref_img = cv2.resize(ref_img, (96, 96))
        ref_img = cv2.cvtColor(ref_img, cv2.COLOR_BGR2RGB)
        ref_tensor = torch.from_numpy(ref_img).float().permute(2, 0, 1) / 255.0
        
        # 5. Concatenate for Generator Input (Channel dim)
        # Expected shape: (6, 96, 96)
        video_input = torch.cat([masked, ref_tensor], dim=0)
        
        # 6. Load Audio Window
        # Optimization: Don't reload mel every time.
        # Ideally we use a cache or memory map. For now, load on demand (slow) or assume small dataset.
        # Better: Pass the full mel array if small enough, or rely on OS caching.
        mel = np.load(mel_path) # (T, 80)
        
        # Calculate window
        t = frame_idx / self.fps
        center_idx = int(t * self.sr / self.hop_length)
        start_idx = center_idx - self.mel_step_size // 2
        end_idx = start_idx + self.mel_step_size
        
        audio_window = mel[start_idx:end_idx, :] # (16, 80)
        audio_tensor = torch.from_numpy(audio_window).float().unsqueeze(0) # (1, 16, 80) -> wait, models usually expect (1, 80, 16)?
        
   

        audio_tensor = audio_tensor.permute(0, 2, 1) # (1, 80, 16)
        
        return video_input, audio_tensor, img_tensor
        # Returns:
        # video_input: (6, 96, 96)
        # audio_tensor: (1, 80, 16)
        # img_tensor: (3, 96, 96) (Target)
