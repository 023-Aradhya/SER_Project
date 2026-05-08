import numpy as np
import tensorflow as tf
import pickle
import tempfile

from utils.preprocess import preprocess_audio
from utils.features import extract_features


# ================= LOAD MODEL =================
model = tf.keras.models.load_model(
    "model/best_ser_model.keras"
)

# ================= LOAD NORMALIZATION =================
train_mean = np.load(
    "model/train_mean.npy"
)

train_std = np.load(
    "model/train_std.npy"
)

# REMOVE EXTRA DIMS IF PRESENT
train_mean = train_mean.squeeze()
train_std = train_std.squeeze()

# ================= LOAD LABEL ENCODER =================
with open("model/label_encoder.pkl", "rb") as f:

    label_encoder = pickle.load(f)


# ================= PREDICTION FUNCTION =================
def predict_emotion(audio_path):

    # ================= SAVE TEMP FILE =================
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".wav"
    ) as tmp_file:

        # RESET POINTER
        audio_path.seek(0)

        # WRITE FILE
        tmp_file.write(
            audio_path.read()
        )

        # FORCE SAVE
        tmp_file.flush()

        temp_path = tmp_file.name

    # ================= PREPROCESS =================
    audio, sr = preprocess_audio(
        temp_path
    )

    # ================= FEATURE EXTRACTION =================
    features = extract_features(
        audio,
        sr
    )

    # ================= NORMALIZATION =================
    features = features.astype(np.float32)

    features = (
        features - train_mean
    ) / (
        train_std + 1e-8
    )

    # ================= ADD BATCH DIMENSION =================
    if len(features.shape) == 3:

        features = np.expand_dims(
            features,
            axis=0
        )

    # DEBUG
    print("Feature Shape:", features.shape)

    # ================= PREDICTION =================
    prediction = model.predict(
        features,
        verbose=0
    )

    # ================= GET CLASS =================
    predicted_index = np.argmax(
        prediction
    )

    predicted_emotion = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = np.max(
        prediction
    ) * 100

    return (
        predicted_emotion,
        confidence,
        prediction[0]
    )