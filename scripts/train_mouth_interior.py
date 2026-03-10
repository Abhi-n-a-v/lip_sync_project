import os
import sys
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from datasets.lipsync_dataset import LipSyncDataset
from models.mouth_interior_net import MouthInteriorNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EPOCHS = 20
BATCH_SIZE = 32
LR = 1e-4

CHECKPOINT_DIR = "checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

def train():
    print("[INFO] Training Mouth Interior Generator")
    print("[INFO] Device:", DEVICE)

    dataset = LipSyncDataset("data")
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        drop_last=True
    )

    model = MouthInteriorNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for masked, audio, target in pbar:
            masked = masked.to(DEVICE)    # (B,3,96,96)
            audio = audio.to(DEVICE)     # (B,400)
            target = target.to(DEVICE)   # (B,3,96,96)

            pred = model(masked, audio)

            loss = torch.mean(torch.abs(pred - target))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            pbar.set_postfix({
                "L1": f"{loss.item():.4f}"
            })

        ckpt = os.path.join(
            CHECKPOINT_DIR,
            f"mouth_epoch_{epoch+1}.pth"
        )
        torch.save(model.state_dict(), ckpt)
        print("[SAVE]", ckpt)

    print("✅ Training complete")

if __name__ == "__main__":
    train()
