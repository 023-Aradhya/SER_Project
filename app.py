import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import librosa
import librosa.display
import pickle
from streamlit_mic_recorder import mic_recorder

from utils.preprocess import preprocess_audio
from utils.features import extract_features
from utils.predict import predict_emotion


# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="Speech Emotion Recognition",
    layout="centered"
)

# ================= TITLE =================
st.title("🎙️ Speech Emotion Recognition")

st.write(
    "Upload a WAV audio file and the model will predict the emotion."
)

# ================= LOAD LABEL ENCODER =================
with open("model/label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)


# ================= FILE UPLOAD =================
uploaded_file = st.file_uploader(
    "Upload WAV File",
    type=["wav"]
)


# ================= MICROPHONE RECORDING =================
st.subheader("🎤 Record Audio")

audio_recording = mic_recorder(
    start_prompt="Start Recording",
    stop_prompt="Stop Recording",
    just_once=True
)

if audio_recording:

    st.audio(audio_recording["bytes"])

    import tempfile

    # RAW AUDIO BYTES
    audio_data = audio_recording["bytes"]

    # SAVE RECORDING
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    ) as tmp_file:

        tmp_file.write(audio_data)

        tmp_file.flush()

        temp_path = tmp_file.name

    try:

    # ================= PREPROCESS =================
        audio, sr = preprocess_audio(
            temp_path
        )

        # ================= WAVEFORM =================
        st.subheader("📈 Waveform")

        fig, ax = plt.subplots(figsize=(10, 3))

        librosa.display.waveshow(
            audio,
            sr=sr,
            ax=ax
        )

        ax.set_title("Recorded Audio Waveform")

        st.pyplot(fig)

        # ================= FEATURE EXTRACTION =================
        features = extract_features(
            audio,
            sr
        )

        # ================= MFCC VISUALIZATION =================
        st.subheader("🎵 MFCC Feature Map")

        fig, ax = plt.subplots(figsize=(10, 4))

        img = ax.imshow(
            features[:, :, 0],
            aspect='auto',
            origin='lower',
            cmap='viridis'
        )

        plt.colorbar(img, ax=ax)

        ax.set_title("MFCC")

        st.pyplot(fig)

        # ================= PREDICTION =================
        with open(temp_path, "rb") as audio_file:

            predicted_emotion, confidence, probs = predict_emotion(
                audio_file
            )

        # ================= OUTPUT =================
        st.subheader("🎯 Prediction")

        st.success(
            f"Predicted Emotion: {predicted_emotion}"
        )

        st.write(
            f"Confidence: {confidence:.2f}%"
        )

        # ================= PROBABILITY GRAPH =================
        st.subheader("📊 Emotion Probabilities")

        emotions = label_encoder.classes_

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.bar(
            emotions,
            probs
        )

        ax.set_ylim([0, 1])

        ax.set_ylabel("Probability")

        ax.set_title("Emotion Prediction Scores")

        st.pyplot(fig)

    except Exception as e:

        st.error(
            f"Microphone audio could not be processed: {e}"
        )
# ================= MAIN =================
if uploaded_file is not None:

    # PLAY AUDIO
    st.audio(uploaded_file)

    # ================= SAVE TEMP FILE =================
    import tempfile

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    ) as tmp_file:

        uploaded_file.seek(0)

        tmp_file.write(
            uploaded_file.read()
        )

        tmp_file.flush()

        temp_path = tmp_file.name

    # ================= PREPROCESS =================
    audio, sr = preprocess_audio(
        temp_path
    )

    # ================= WAVEFORM =================
    st.subheader("📈 Waveform")

    fig, ax = plt.subplots(figsize=(10, 3))

    librosa.display.waveshow(
        audio,
        sr=sr,
        ax=ax
    )

    ax.set_title("Audio Waveform")

    st.pyplot(fig)

    # ================= FEATURE EXTRACTION =================
    features = extract_features(
        audio,
        sr
    )

    # ================= MFCC VISUALIZATION =================
    st.subheader("🎵 MFCC Feature Map")

    fig, ax = plt.subplots(figsize=(10, 4))

    img = ax.imshow(
        features[:, :, 0],
        aspect='auto',
        origin='lower',
        cmap='viridis'
    )

    plt.colorbar(img, ax=ax)

    ax.set_title("MFCC")

    ax.set_xlabel("Time Frames")

    ax.set_ylabel("MFCC Coefficients")

    st.pyplot(fig)

    # ================= PREDICTION =================
    predicted_emotion, confidence, probs = predict_emotion(
        uploaded_file
    )

    # ================= OUTPUT =================
    st.subheader("🎯 Prediction")

    st.success(
        f"Predicted Emotion: {predicted_emotion}"
    )

    st.write(
        f"Confidence: {confidence:.2f}%"
    )

    # ================= PROBABILITY GRAPH =================
    st.subheader("📊 Emotion Probabilities")

    emotions = label_encoder.classes_

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        emotions,
        probs
    )

    ax.set_ylim([0, 1])

    ax.set_ylabel("Probability")

    ax.set_title("Emotion Prediction Scores")

    st.pyplot(fig)
