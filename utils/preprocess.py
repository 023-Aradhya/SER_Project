import librosa
import numpy as np
import soundfile as sf


def fix_length(data, target_len):

    if len(data) >= target_len:

        start = (len(data) - target_len) // 2

        return data[
            start:start + target_len
        ].astype(np.float32)

    pad_len = target_len - len(data)

    pad_left = pad_len // 2

    pad_right = pad_len - pad_left

    if len(data) > 1:

        data = np.pad(
            data,
            (pad_left, pad_right),
            mode='reflect'
        )

    else:

        data = np.pad(
            data,
            (pad_left, pad_right),
            mode='edge'
        )

    return data.astype(np.float32)


def preprocess_audio(
    path,
    sr=16000,
    duration=3,
    apply_preemphasis=True
):

    # ================= LOAD AUDIO =================
    data, original_sr = sf.read(path)

    # CONVERT TO MONO
    if len(data.shape) > 1:

        data = np.mean(
            data,
            axis=1
        )

    # RESAMPLE
    data = librosa.resample(
        data,
        orig_sr=original_sr,
        target_sr=sr
    )

    # ================= TRIM SILENCE =================
    data, _ = librosa.effects.trim(
        data,
        top_db=25
    )

    # ================= HANDLE EMPTY =================
    if len(data) == 0:

        data = np.zeros(
            int(sr * duration)
        )

    # ================= PRE-EMPHASIS =================
    if apply_preemphasis and np.max(np.abs(data)) > 0:

        data = np.append(
            data[0],
            data[1:] - 0.97 * data[:-1]
        )

    # ================= FIX LENGTH =================
    target_len = int(sr * duration)

    data = fix_length(
        data,
        target_len
    )

    # ================= NORMALIZE =================
    if np.max(np.abs(data)) > 0:

        data = data / np.max(np.abs(data))

    return data.astype(np.float32), sr