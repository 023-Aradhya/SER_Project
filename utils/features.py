import librosa
import numpy as np

def extract_features(audio, sr=16000, n_mfcc=40,n_fft=2048, hop_length=512):
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=n_mfcc,
        n_fft=n_fft,
        hop_length=hop_length
    )
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    features = np.stack([mfcc, delta, delta2], axis=-1)
    return features.astype(np.float32)