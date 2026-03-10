import librosa
import numpy as np

def audio_envelope(audio_path, fps=25, sr=16000):
    """
    Converts audio to per-frame mouth openness values.
    Returns a 1D numpy array with values in [0, 1].
    """
    y, _ = librosa.load(audio_path, sr=sr)

    hop = sr // fps
    env = []

    for i in range(0, len(y), hop):
        chunk = y[i:i + hop]
        if len(chunk) == 0:
            env.append(0.0)
        else:
            env.append(np.mean(np.abs(chunk)))

    env = np.array(env)

    # Normalize to [0, 1]
    env = env / (env.max() + 1e-6)

    # Emphasize speech (important)
    env = env ** 0.6

    return env
