import os
import json
import zipfile
import numpy as np
import librosa
from tqdm import tqdm

# ===============================
# CONFIG
# ===============================
CONFIG = {
    "dataset_path": "./dataset",
    "frame_length": 512,
    "hop_length": 256,
    "sr": 16000,

    # SAFE LIMITS FOR RTX 4050 (FAST)
    "limit_files_28": 2000,     # use first 2000 files from 28spk
    "limit_files_56":4000,     # use first 4000 files from 56spk
    "limit_files_test": 300,    # limit test files
}

# ===============================
# Helpers
# ===============================
def extract_zips(base):
    files = {
        'clean_train_28': 'clean_trainset_28spk_wav.zip',
        'clean_train_56': 'clean_trainset_56spk_wav.zip',
        'clean_test':     'clean_testset_wav.zip',

        'noisy_train_28': 'noisy_trainset_28spk_wav.zip',
        'noisy_train_56': 'noisy_trainset_56spk_wav.zip',
        'noisy_test':     'noisy_testset_wav.zip',
    }

    print("\nExtracting ZIP files...")
    for key, fname in files.items():
        zip_path = os.path.join(base, fname)
        out_dir = os.path.join(base, key)

        if not os.path.exists(zip_path):
            print(f"⚠ Missing: {zip_path}")
            continue

        if not os.path.exists(out_dir):
            print(f"Extracting: {fname}")
            with zipfile.ZipFile(zip_path, 'r') as z:
                z.extractall(out_dir)
        else:
            print(f"✓ Already extracted: {out_dir}")


def get_wavs(path):
    lst = []
    for root, dirs, files in os.walk(path):
        for f in files:
            if f.lower().endswith(".wav"):
                lst.append(os.path.join(root, f))
    return sorted(lst)


def pair_by_name(clean_list, noisy_list):
    noisy_map = {os.path.basename(n): n for n in noisy_list}
    pairs = []
    for c in clean_list:
        name = os.path.basename(c)
        if name in noisy_map:
            pairs.append((c, noisy_map[name]))
    return pairs


def frame_audio(path, frame_len, hop_len, sr):
    try:
        audio, sr_loaded = librosa.load(path, sr=sr)
        if len(audio) < frame_len:
            return None
        audio = audio.astype(np.float32)
        # normalize per file to prevent clipping
        m = np.max(np.abs(audio)) + 1e-8
        audio = audio / m

        frames = librosa.util.frame(
            audio,
            frame_length=frame_len,
            hop_length=hop_len
        ).T  # shape: (num_frames, 512)

        return frames.astype(np.float32)
    except:
        return None


# ===============================
# MAIN PREPROCESS FUNCTION
# ===============================
def preprocess():
    base = CONFIG["dataset_path"]

    extract_zips(base)

    # ---------------------------
    # Load file lists
    # ---------------------------
    clean28 = get_wavs(os.path.join(base, "clean_train_28"))
    noisy28 = get_wavs(os.path.join(base, "noisy_train_28"))
    clean56 = get_wavs(os.path.join(base, "clean_train_56"))
    noisy56 = get_wavs(os.path.join(base, "noisy_train_56"))
    clean_test = get_wavs(os.path.join(base, "clean_test"))
    noisy_test = get_wavs(os.path.join(base, "noisy_test"))

    test_pairs = pair_by_name(clean_test, noisy_test)

    # apply limits for speed/memory
    clean28 = clean28[:CONFIG["limit_files_28"]]
    noisy28 = noisy28[:CONFIG["limit_files_28"]]
    clean56 = clean56[:CONFIG["limit_files_56"]]
    noisy56 = noisy56[:CONFIG["limit_files_56"]]
    test_pairs = test_pairs[:CONFIG["limit_files_test"]]

    print("\nFiles selected:")
    print("  Train 28:", len(clean28))
    print("  Train 56:", len(clean56))
    print("  Test:", len(test_pairs))

    pairs_28 = pair_by_name(clean28, noisy28)
    pairs_56 = pair_by_name(clean56, noisy56)

    all_train_pairs = pairs_28 + pairs_56

    print("Total train pairs:", len(all_train_pairs))

    # ---------------------------
    # Count total frames to preallocate memmap
    # ---------------------------
    frame_len = CONFIG["frame_length"]
    hop = CONFIG["hop_length"]

    total_frames = 0
    print("\nCounting frames...")
    for (c, n) in tqdm(all_train_pairs):
        f = frame_audio(c, frame_len, hop, CONFIG["sr"])
        if f is not None:
            total_frames += len(f)

    # same for test
    total_frames_test = 0
    for (c, n) in tqdm(test_pairs):
        f = frame_audio(c, frame_len, hop, CONFIG["sr"])
        if f is not None:
            total_frames_test += len(f)

    print(f"\nTotal TRAIN frames: {total_frames}")
    print(f"Total TEST frames:  {total_frames_test}")

    # ---------------------------
    # Create memmap files
    # ---------------------------
    train_clean_mem = np.memmap(
        os.path.join(base, "processed_clean.npy"),
        dtype="float32",
        mode="w+",
        shape=(total_frames, frame_len),
    )
    train_noisy_mem = np.memmap(
        os.path.join(base, "processed_noisy.npy"),
        dtype="float32",
        mode="w+",
        shape=(total_frames, frame_len),
    )

    test_clean_mem = np.memmap(
        os.path.join(base, "processed_clean_test.npy"),
        dtype="float32",
        mode="w+",
        shape=(total_frames_test, frame_len),
    )
    test_noisy_mem = np.memmap(
        os.path.join(base, "processed_noisy_test.npy"),
        dtype="float32",
        mode="w+",
        shape=(total_frames_test, frame_len),
    )

    # ---------------------------
    # Fill memmaps (TRAIN)
    # ---------------------------
    idx = 0
    print("\nProcessing TRAIN into memmap...")
    scaler_max = 0.0

    for clean_path, noisy_path in tqdm(all_train_pairs):
        c_frames = frame_audio(clean_path, frame_len, hop, CONFIG["sr"])
        n_frames = frame_audio(noisy_path, frame_len, hop, CONFIG["sr"])

        if c_frames is None or n_frames is None:
            continue

        L = min(len(c_frames), len(n_frames))
        c_frames = c_frames[:L]
        n_frames = n_frames[:L]

        train_clean_mem[idx:idx+L] = c_frames
        train_noisy_mem[idx:idx+L] = n_frames

        # track global max for scaling
        scaler_max = max(scaler_max, float(np.max(np.abs(n_frames))))
        idx += L

    # ---------------------------
    # Fill memmaps (TEST)
    # ---------------------------
    idx_t = 0
    print("\nProcessing TEST into memmap...")
    for clean_path, noisy_path in tqdm(test_pairs):
        c_frames = frame_audio(clean_path, frame_len, hop, CONFIG["sr"])
        n_frames = frame_audio(noisy_path, frame_len, hop, CONFIG["sr"])

        if c_frames is None or n_frames is None:
            continue

        L = min(len(c_frames), len(n_frames))
        c_frames = c_frames[:L]
        n_frames = n_frames[:L]

        test_clean_mem[idx_t:idx_t+L] = c_frames
        test_noisy_mem[idx_t:idx_t+L] = n_frames

        idx_t += L

    # flush writes
    train_clean_mem.flush()
    train_noisy_mem.flush()
    test_clean_mem.flush()
    test_noisy_mem.flush()

    # ---------------------------
    # Save scaler
    # ---------------------------
    scaler = {"global_max": float(scaler_max)}
    with open(os.path.join(base, "scaler.json"), "w") as f:
        json.dump(scaler, f, indent=4)

    print("\nPREPROCESSING COMPLETE!")
    print("Files generated:")
    print(" - processed_clean.npy")
    print(" - processed_noisy.npy")
    print(" - processed_clean_test.npy")
    print(" - processed_noisy_test.npy")
    print(" - scaler.json")


# ===============================
# Run
# ===============================
if __name__ == "__main__":
    preprocess()
