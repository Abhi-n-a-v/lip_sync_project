import os
import urllib.request
from tqdm import tqdm

def download_weights():
    url = "https://huggingface.co/camenduru/Wav2Lip/resolve/main/checkpoints/wav2lip_gan.pth"
    out_dir = "checkpoints"
    out_path = os.path.join(out_dir, "lipsync_expert.pth")
    
    os.makedirs(out_dir, exist_ok=True)
    
    if os.path.exists(out_path):
        print(f"Weights already exist at {out_path}")
        return

    print(f"Downloading pre-trained weights to {out_path}...")
    
    # Custom hook for progress bar
    with tqdm(unit='B', unit_scale=True, miniters=1, desc="Downloading") as t:
        def reporthook(blocknum, blocksize, totalsize):
            t.total = totalsize
            t.update(blocksize)

        urllib.request.urlretrieve(url, out_path, reporthook=reporthook)
        
    print("Download complete!")

if __name__ == "__main__":
    download_weights()
