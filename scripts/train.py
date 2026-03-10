import os, sys, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn as nn

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from datasets.lipsync_dataset import LipSyncDataset
from models.lipsync_generator import LipSyncGenerator

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 30
BATCH = 16 
LR = 1e-4
CHECKPOINT_PATH = "checkpoints/lipsync_expert.pth"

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
    print("Checkpoint loaded successfully!")

def train():
    ds = LipSyncDataset("data")
    if len(ds) == 0:
        print("No data found! Please run data extraction scripts first.")
        return
        
    dl = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=0) 

    model = LipSyncGenerator().to(DEVICE)
    
    if os.path.exists(CHECKPOINT_PATH):
        try:
            load_checkpoint(model, CHECKPOINT_PATH)
        except Exception as e:
            print(f"Could not load checkpoint: {e}")
            print("Starting from scratch...")
    else:
        print("Pre-trained weights not found. You should run 'scripts/download_weights.py' first for best results.")

    opt = torch.optim.Adam(model.parameters(), lr=LR)

    os.makedirs("checkpoints", exist_ok=True)

    print(f"Starting training on {DEVICE}...")
    for ep in range(EPOCHS):
        model.train()
        pbar = tqdm(dl, desc=f"Epoch {ep+1}/{EPOCHS}")

        for video_input, audio_input, target in pbar:
            # video_input: (B, 6, 96, 96)
            # audio_input: (B, 1, 80, 16)
            # target: (B, 3, 96, 96)
            
            video_input, audio_input, target = video_input.to(DEVICE), audio_input.to(DEVICE), target.to(DEVICE)

          
            pred = model(audio_input, video_input)
            
            loss = F.l1_loss(pred, target)

            opt.zero_grad()
            loss.backward()
            opt.step()

            pbar.set_postfix({"L1": f"{loss.item():.4f}"})

        torch.save(model.state_dict(), f"checkpoints/lipsync_epoch_{ep+1}.pth")

if __name__ == "__main__":
    train()
