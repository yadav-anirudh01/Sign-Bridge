"""
STEP 2: Train the LSTM Model
--------------------------------
Run this AFTER collect_data.py has filled up the MP_Data/ folder with
sequences for every sign.

HOW TO RUN:
    python train_model.py

This loads all COMPLETE recorded sequences (skips any clip that's missing
frames - e.g. if data collection was interrupted partway through a clip),
trains an LSTM neural network, and saves:
    - sign_model.h5   (the trained model)
    - actions.npy     (the list of sign labels, in the order used for training)
"""

import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from config import SIGNS, DATA_PATH, SEQUENCE_LENGTH, NUM_SEQUENCES, MODEL_FILE, ACTIONS_FILE


def load_data():
    label_map = {label: num for num, label in enumerate(SIGNS)}
    sequences, labels = [], []

    print("Scanning available data per sign:")
    for action in SIGNS:
        action_path = os.path.join(DATA_PATH, action)
        usable_clips = 0
        skipped_clips = 0

        if not os.path.isdir(action_path):
            print(f"  {action}: NO DATA FOUND (folder missing) - skipping entirely")
            continue

        # Check every clip folder that exists (not just 0..NUM_SEQUENCES-1,
        # in case you collected extra or fewer than the configured amount)
        clip_folders = sorted(os.listdir(action_path), key=lambda x: int(x) if x.isdigit() else -1)

        for clip in clip_folders:
            clip_path = os.path.join(action_path, clip)
            if not os.path.isdir(clip_path):
                continue

            window = []
            complete = True
            for frame_num in range(SEQUENCE_LENGTH):
                frame_path = os.path.join(clip_path, f"{frame_num}.npy")
                if not os.path.isfile(frame_path):
                    complete = False
                    break
                window.append(np.load(frame_path))

            if complete:
                sequences.append(window)
                labels.append(label_map[action])
                usable_clips += 1
            else:
                skipped_clips += 1

        print(f"  {action}: {usable_clips} usable clips" + (f" ({skipped_clips} incomplete, skipped)" if skipped_clips else ""))

    X = np.array(sequences)          # shape: (samples, 30, 126)
    y = to_categorical(labels, num_classes=len(SIGNS)).astype(int)
    return X, y


def build_model(num_classes):
    model = Sequential()
    model.add(LSTM(64, return_sequences=True, activation="relu", input_shape=(SEQUENCE_LENGTH, 126)))
    model.add(LSTM(128, return_sequences=True, activation="relu"))
    model.add(LSTM(64, return_sequences=False, activation="relu"))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(num_classes, activation="softmax"))
    model.compile(optimizer="Adam", loss="categorical_crossentropy", metrics=["categorical_accuracy"])
    return model


def main():
    print("Loading recorded sequences...")
    X, y = load_data()
    print(f"\nTotal usable sequences: {X.shape[0]} across {len(SIGNS)} signs")

    if X.shape[0] < 20:
        print("WARNING: very little data loaded - check that MP_Data/ has your recordings.")
        return

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    model = build_model(num_classes=len(SIGNS))
    print("Training... (this can take a few minutes on CPU)")
    model.fit(X_train, y_train, epochs=100, validation_data=(X_test, y_test))

    loss, acc = model.evaluate(X_test, y_test)
    print(f"\nTest accuracy: {acc*100:.1f}%")

    model.save(MODEL_FILE)
    np.save(ACTIONS_FILE, np.array(SIGNS))
    print(f"Model saved to {MODEL_FILE}, labels saved to {ACTIONS_FILE}")


if __name__ == "__main__":
    main()