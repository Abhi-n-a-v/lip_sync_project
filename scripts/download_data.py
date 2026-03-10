import os
import requests
import zipfile
import tarfile
from tqdm import tqdm

# Config
SPEAKERS = [1, 3, 4, 5] # We already have s2
BASE_URL = "http://spandh.dcs.shef.ac.uk/gridcorpus"
OUTPUT_DIR = "data/raw_videos"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def download_file(url, output_path):
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    if response.status_code != 200:
        print(f"❌ Failed to download {url} (Status: {response.status_code})")
        return False

    with open(output_path, 'wb') as file, tqdm(
        desc=output_path,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(chunk_size=1024):
            size = file.write(data)
            bar.update(size)
    return True

def extract_file(file_path, extract_to):
    print(f"📦 Extracting {file_path}...")
    if file_path.endswith('.zip'):
        with zipfile.ZipFile(file_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    elif file_path.endswith('.tar') or file_path.endswith('.tar.gz'):
        with tarfile.open(file_path, 'r') as tar_ref:
            tar_ref.extractall(extract_to)
    
    # Grid usually extracts to a subdirectory like 's1', which is what we want
    print(f"✅ Extracted to {extract_to}")

for spk_id in SPEAKERS:
    # URL Format: http://spandh.dcs.shef.ac.uk/gridcorpus/s1/video/s1.mpg_vcd.zip
    file_name = f"s{spk_id}.mpg_vcd.zip"
    url = f"{BASE_URL}/s{spk_id}/video/{file_name}"
    output_zip = os.path.join(OUTPUT_DIR, file_name)
    
    print(f"\n⬇️ Processing Speaker {spk_id}...")
    
    # Check if exists and is valid
    if os.path.exists(output_zip):
        try:
            with zipfile.ZipFile(output_zip, 'r') as z:
                if z.testzip() is None:
                    print("  File already exists and is valid, skipping download.")
                    # Extract
                    extract_file(output_zip, OUTPUT_DIR)
                    # Cleanup
                    os.remove(output_zip)
                    continue
        except:
            print("  File exists but is corrupt. Deleting and re-downloading.")
            os.remove(output_zip)

    # Download
    try:
        if download_file(url, output_zip):
            # Extract
            extract_file(output_zip, OUTPUT_DIR)
            # Cleanup
            os.remove(output_zip)
    except Exception as e:
        print(f"❌ Error downloading: {e}")
        if os.path.exists(output_zip):
            os.remove(output_zip) # Delete partial file

print("\n✨ All downloads complete.")
