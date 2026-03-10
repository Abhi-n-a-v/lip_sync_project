import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

# Setup paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from datasets.lipsync_dataset import LipSyncDataset
from models.lipsync_generator import LipSyncGenerator
from models.discriminator import MouthDiscriminator

# Config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
EPOCHS = 50
BATCH_SIZE = 8 # Reduced batch size for GAN stability + VRAM
LR_GEN = 1e-4
LR_DISC = 1e-4
GAN_WEIGHT = 0.007 
CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def load_checkpoint(model, path):
    print(f"Loading checkpoint from {path}")
    checkpoint = torch.load(path, map_location=DEVICE)
    # Handle state dict keys
    s = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    new_s = {}
    for k, v in s.items():
        if k.startswith("module."):
            new_s[k[7:]] = v
        else:
            new_s[k] = v
    model.load_state_dict(new_s, strict=False)
    print("Checkpoint loaded!")

def train_gan():
    print(f"🚀 Starting GAN Training on {DEVICE}")
    
    # 1. Dataset
    train_dataset = LipSyncDataset("data")
    if len(train_dataset) == 0:
        print("❌ No data found. Please run 'scripts/extract_frames.py' and 'scripts/extract_audio_features.py' first.")
        return
        
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    # 2. Models
    generator = LipSyncGenerator().to(DEVICE)
    discriminator = MouthDiscriminator().to(DEVICE)

    # Load Checkpoint logic
    start_epoch = 0
    latest_checkpoint = None
    
    # 1. Check for latest training checkpoint
    checkpoints = [f for f in os.listdir(CHECKPOINT_DIR) if f.startswith("lipsync_gan_epoch_") and f.endswith(".pth")]
    if checkpoints:
        # Extract epoch numbers
        checkpoints.sort(key=lambda x: int(x.split("_")[-1].split(".")[0]))
        latest_checkpoint = os.path.join(CHECKPOINT_DIR, checkpoints[-1])
        start_epoch = int(checkpoints[-1].split("_")[-1].split(".")[0])
        print(f"🔄 Resuming from epoch {start_epoch}: {latest_checkpoint}")
        
        try:
            # We save the full dict, so we load it properly
            ckpt = torch.load(latest_checkpoint, map_location=DEVICE)
            generator.load_state_dict(ckpt['state_dict'])
            # Ideally load optimizer too: opt_gen.load_state_dict(ckpt['optimizer'])
        except Exception as e:
            print(f"⚠️ Error resuming: {e}. Starting fresh.")
            start_epoch = 0
            latest_checkpoint = None

    # 2. If no resume checkpoint, try pre-trained weights
    if latest_checkpoint is None:
        pretrained_path = os.path.join(CHECKPOINT_DIR, "lipsync_expert.pth")
        if os.path.exists(pretrained_path):
            try:
                load_checkpoint(generator, pretrained_path)
                print("✅ Loaded pre-trained generator weights (Wav2Lip-GAN)")
            except Exception as e:
                print(f"⚠️ Could not load pre-trained weights: {e}")
        else:
            print("⚠️ No pre-trained weights found. Training from scratch (This will take a long time).")

    # 3. Optimizers
    opt_gen = torch.optim.Adam(generator.parameters(), lr=LR_GEN, betas=(0.5, 0.999))
    opt_disc = torch.optim.Adam(discriminator.parameters(), lr=LR_DISC, betas=(0.5, 0.999))

    # 4. Loss
    criterion_gan = nn.BCELoss() # Binary Cross Entropy (Real vs Fake)
    criterion_l1 = nn.L1Loss()

    for epoch in range(start_epoch, EPOCHS):
        generator.train()
        discriminator.train()
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        
        for batch_idx, (video_input, audio_input, target) in enumerate(loop):
            # Move to device
            video_input = video_input.to(DEVICE) # (B, 6, 96, 96)
            audio_input = audio_input.to(DEVICE) # (B, 1, 80, 16)
            target = target.to(DEVICE)           # (B, 3, 96, 96) -> Real Image
            
            # ---------------------
            # Train Discriminator
            # ---------------------
            opt_disc.zero_grad()
            
            # Generate fake frames
            with torch.no_grad():
                fake_frames = generator(audio_input, video_input)
            
            # Discriminator forward
            # Depending on your discriminator implementation, it might output a single value or a map.
            # models/discriminator.py likely outputs (B*PatchSize)
            pred_real = discriminator(target)
            pred_fake = discriminator(fake_frames)
            
            # Loss
            # Create labels (1 for real, 0 for fake)
            # Resize labels to match output shape if necessary
            loss_d_real = F.mse_loss(pred_real, torch.ones_like(pred_real)) # LSGAN uses MSE usually, or split BCE
            loss_d_fake = F.mse_loss(pred_fake, torch.zeros_like(pred_fake))
            
            loss_disc = (loss_d_real + loss_d_fake) * 0.5
            
            loss_disc.backward()
            opt_disc.step()

            # -----------------
            # Train Generator
            # -----------------
            opt_gen.zero_grad()
            
            # Re-generate (to track gradients)
            fake_frames = generator(audio_input, video_input)
            pred_fake = discriminator(fake_frames)
            
            # GAN Loss for Generator (Generator wants Discriminator to say "1")
            loss_gen_gan = F.mse_loss(pred_fake, torch.ones_like(pred_fake))
            
            # L1 Reconstruction Loss
            loss_l1 = criterion_l1(fake_frames, target)
            
            # Total Loss
            loss_gen = loss_l1 + (GAN_WEIGHT * loss_gen_gan)
            
            loss_gen.backward()
            opt_gen.step()
            
            # Update Progress Bar
            loop.set_postfix({
                "L1": f"{loss_l1.item():.4f}", 
                "GAN": f"{loss_gen_gan.item():.4f}",
                "D_Loss": f"{loss_disc.item():.4f}"
            })
            
        # Save checkpoints
        if (epoch + 1) % 1 == 0:
            torch.save({
                'epoch': epoch,
                'state_dict': generator.state_dict(),
                'optimizer': opt_gen.state_dict(),
            }, os.path.join(CHECKPOINT_DIR, f"lipsync_gan_epoch_{epoch+1}.pth"))
            
    print("✅ Training Complete!")

if __name__ == "__main__":
    train_gan()
