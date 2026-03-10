import gradio as gr
import os
import subprocess
import time
from datetime import datetime
import glob
import shutil

# --------------------------------------------------------------------------------
# Constants & Helper Functions
# --------------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, "scripts")
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

os.makedirs(DATA_ROOT, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_available_models():
    """Returns a list of .pth files in the checkpoints directory."""
    models = glob.glob(os.path.join(CHECKPOINT_DIR, "*.pth"))
    # Filter to show most recent first
    models.sort(key=os.path.getmtime, reverse=True)
    return [os.path.basename(m) for m in models]

def log(message, history=""):
    """Simple logging helper for the UI."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    new_log = f"[{timestamp}] {message}"
    print(new_log)
    if history:
        return history + "\n" + new_log
    return new_log

# --------------------------------------------------------------------------------
# Logic: Training (One-Shot)
# --------------------------------------------------------------------------------
def train_new_identity(video_file, epochs, progress=gr.Progress()):
    if video_file is None:
        return "❌ Error: No video uploaded.", get_available_models()
    
    logs = ""
    logs = log(f"🚀 Starting training process...", logs)
    
    # 1. Setup Unique ID
    # Use standard format: "custom_YYYYMMDD_HHMMSS"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name_base = f"custom_{timestamp}"
    
    # 2. Save Input Video
    logs = log(f"📂 Preparing workspace for '{model_name_base}'...", logs)
    
    # data/raw_videos/custom_.../video.mp4
    speaker_dir = os.path.join(DATA_ROOT, "raw_videos", model_name_base)
    os.makedirs(speaker_dir, exist_ok=True)
    
    target_video_path = os.path.join(speaker_dir, "video.mp4")
    shutil.copy(video_file, target_video_path)
    
    # 3. Prepare Data (Extract Lips & Audio)
    logs = log(f"💋 Extracting lips and audio features...", logs)
    progress(0.1, desc="Preparing Data")
    
    run_data_dir = os.path.join(DATA_ROOT, "training_runs", model_name_base)
    
    cmd_prep = [
        "python", os.path.join(SCRIPTS_DIR, "prepare_one_shot_data.py"),
        "--video_path", target_video_path,
        "--output_dir", run_data_dir
    ]
    
    try:
        subprocess.run(cmd_prep, check=True)
    except subprocess.CalledProcessError as e:
        return log(f"❌ Data preparation failed: {e}", logs), get_available_models()

    # 4. Train Model
    logs = log(f"🧠 Training model for {epochs} epochs...", logs)
    progress(0.3, desc="Training")
    
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f"{model_name_base}.pth")
    base_model = os.path.join(CHECKPOINT_DIR, "lipsync_model.pth")
    
    cmd_train = [
        "python", os.path.join(SCRIPTS_DIR, "train_one_shot.py"),
        "--data_root", run_data_dir,
        "--output_path", checkpoint_path,
        "--epochs", str(int(epochs))
    ]
    
    if os.path.exists(base_model):
        cmd_train.extend(["--base_model", base_model])

    try:
        subprocess.run(cmd_train, check=True)
    except subprocess.CalledProcessError as e:
        return log(f"❌ Training failed: {e}", logs), get_available_models()
        
    logs = log(f"✅ Training complete! Model saved to: {checkpoint_path}", logs)
    progress(1.0, desc="Done")
    
    return logs, gr.update(choices=get_available_models(), value=f"{model_name_base}.pth")

# --------------------------------------------------------------------------------
# Logic: Inference (Generation)
# --------------------------------------------------------------------------------
def generate_video_avatar(model_name, audio_file, progress=gr.Progress()):
    if not model_name or not audio_file:
        return None, "❌ Error: Missing inputs."
        
    # 1. Find the Model
    checkpoint_path = os.path.join(CHECKPOINT_DIR, model_name)
    if not os.path.exists(checkpoint_path):
        return None, f"❌ Error: Model {model_name} not found."
    
    # 2. Find the Source Video
    # We assume model name is "custom_TIMESTAMP.pth"
    # And video is at "data/raw_videos/custom_TIMESTAMP/video.mp4"
    model_basename = os.path.splitext(model_name)[0] # remove .pth
    
    face_video_path = os.path.join(DATA_ROOT, "raw_videos", model_basename, "video.mp4")
    
    if not os.path.exists(face_video_path):
        # Fallback check for "lipsync_model" or if user manually moved files
        if model_name == "lipsync_model.pth":
             return None, "❌ Default model selected. Please select a CUSTOM trained model to use the Avatar feature."
        return None, f"❌ Error: Source video for '{model_name}' not found at {face_video_path}."

    # 3. Output Path
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(OUTPUT_DIR, f"result_{timestamp}.mp4")
    
    status = f"🚀 Processing with Avatar: {model_basename}..."
    print(status)
    progress(0.1, desc="Starting Inference")
    
    cmd_infer = [
        "python", os.path.join(SCRIPTS_DIR, "inference_video.py"),
        "--face", face_video_path,
        "--audio", audio_file,
        "--out", output_path,
        "--checkpoint", checkpoint_path
    ]
    
    try:
        subprocess.run(cmd_infer, check=True)
        progress(1.0, desc="Done")
        return output_path, f"✅ Done! Saved to {output_path}"
    except subprocess.CalledProcessError as e:
        return None, f"❌ Error during inference: {e}"


# --------------------------------------------------------------------------------
# UI Layout
# --------------------------------------------------------------------------------
custom_css = """
.gr-button-primary {background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%); border: none;}
"""

with gr.Blocks(css=custom_css, title="Lip Sync Studio", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🗣️ Lip Sync Studio")
    
    with gr.Tabs():
        # -------------------
        # TAB 1: TRAIN
        # -------------------
        with gr.TabItem("🧠 1. Create Avatar"):
            gr.Markdown("Upload a video of a person speaking. The AI will learn their identity (Avatar).")
            
            with gr.Row():
                with gr.Column():
                    train_video_input = gr.Video(label="Training Video (Person Speaking)", sources=["upload"])
                    train_epochs = gr.Slider(minimum=10, maximum=500, value=100, step=10, label="Training Epochs")
                    gr.Markdown("*Higher epochs = better quality (100-200 recommended).*")
                    
                    train_btn = gr.Button("Please Wait...", variant="primary", size="lg", interactive=True)
                    train_btn.value = "🏋️ Create Avatar"
                
                with gr.Column():
                    train_logs = gr.Textbox(label="Status Logs", lines=12, interactive=False)
            
        # -------------------
        # TAB 2: GENERATE
        # -------------------
        with gr.TabItem("🎬 2. Generate Video"):
            gr.Markdown("Select an Avatar (trained model) and upload Audio.")
            
            with gr.Row():
                with gr.Column():
                    gen_model_dropdown = gr.Dropdown(
                        label="Select Avatar", 
                        choices=get_available_models(),
                        value=None,
                        interactive=True
                    )
                    gen_refresh_btn = gr.Button("🔄 Refresh Avatars", size="sm")
                    
                    gen_audio_input = gr.Audio(label="Voice Input", type="filepath", sources=["upload", "microphone"])
                    
                    gen_btn = gr.Button("🚀 Animate Avatar", variant="primary", size="lg")
                
                with gr.Column():
                    gen_video_output = gr.Video(label="Generated Result")
                    gen_status = gr.Textbox(label="Status", interactive=False)

    # -------------------
    # Event Wiring
    # -------------------
    
    # Refresh models
    gen_refresh_btn.click(
        fn=lambda: gr.update(choices=get_available_models()),
        inputs=[],
        outputs=[gen_model_dropdown]
    )
    
    # Train
    train_btn.click(
        fn=train_new_identity,
        inputs=[train_video_input, train_epochs],
        outputs=[train_logs, gen_model_dropdown] 
    ).then(
        fn=lambda: gr.update(choices=get_available_models()), # Auto refresh after train
        inputs=[],
        outputs=[gen_model_dropdown]
    )
    
    # Generate
    gen_btn.click(
        fn=generate_video_avatar,
        inputs=[gen_model_dropdown, gen_audio_input],
        outputs=[gen_video_output, gen_status]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)
