import gradio as gr
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import tempfile

from utils.preprocess import preprocess_audio
from utils.features import extract_features
from utils.predict import predict_emotion


# ================= MAIN FUNCTION =================
def predict_audio(audio_path):

    if isinstance(audio_path, tuple):

        sr, audio_data = audio_path

        import soundfile as sf
        import tempfile

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav"
        ) as tmp_file:

            sf.write(
                tmp_file.name,
                audio_data,
                sr
            )

            audio_path = tmp_file.name

    else:

        audio_path = audio_path
        
    # ================= PREPROCESS =================
    audio, sr = preprocess_audio(
        audio_path
    )

    # ================= FEATURE EXTRACTION =================
    features = extract_features(
        audio,
        sr
    )

    # ================= PREDICTION =================
    with open(audio_path, "rb") as f:

        predicted_emotion, confidence, probs = predict_emotion(
            f
        )

    # ================= WAVEFORM =================
    fig_wave, ax = plt.subplots(figsize=(10, 3))

    librosa.display.waveshow(
        audio,
        sr=sr,
        ax=ax
    )

    ax.set_title("Waveform")

    # ================= MFCC =================
    fig_mfcc, ax2 = plt.subplots(figsize=(10, 4))

    img = ax2.imshow(
        features[:, :, 0],
        aspect='auto',
        origin='lower',
        cmap='viridis'
    )

    plt.colorbar(img, ax=ax2)

    ax2.set_title("MFCC")

    return (
        predicted_emotion,
        f"{confidence:.2f}%",
        fig_wave,
        fig_mfcc
    )


# ================= GRADIO INTERFACE =================
interface = gr.Interface(
    fn=predict_audio,

    inputs=gr.Audio(
        sources=["microphone", "upload"],
        type="filepath"
    ),

    outputs=[
        gr.Textbox(label="Predicted Emotion"),
        gr.Textbox(label="Confidence"),
        gr.Plot(label="Waveform"),
        gr.Plot(label="MFCC")
    ],

    title="Speech Emotion Recognition",

    description="Upload or record audio for emotion prediction."
)

# ================= LAUNCH =================
interface.launch()