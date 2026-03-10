import librosa
import numpy as np

def extract_mel(audio_path):
    audio, _ = librosa.load(audio_path, sr=16000)
    mel = librosa.feature.melspectrogram(
        y=audio, sr=16000, n_mels=80,
        hop_length=640, win_length=800
    )
    return librosa.power_to_db(mel).T
