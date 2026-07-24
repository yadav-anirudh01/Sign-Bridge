"""
STEP 1: Data Collection (Movement-based, auto-batch per sign)
------------------------------------------------------------------
Records a SEQUENCE of 30 frames per sample (captures hand MOVEMENT, not
just a static shape).

HOW TO RUN:
    python collect_data.py

CONTROLS (shown on screen too):
    - Press 's' -> automatically records ALL clips for the CURRENT sign,
                   one after another. Before EACH clip, you get a 5-second
                   "Get ready" countdown to position your hand(s), then it
                   records for ~1 second. This repeats until all clips for
                   that sign are done, then it moves to the next sign
                   automatically (still waiting for you to press 's' again).
    - Press 'n' -> skip the rest of the current sign's clips, move to next sign
    - Press 'q' -> quit immediately, for good (already-recorded data stays saved)
"""

import cv2
import mediapipe as mp
import numpy as np
import os
from config import SIGNS, DATA_PATH, SEQUENCE_LENGTH, NUM_SEQUENCES

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

COUNTDOWN_SECONDS = 5


def extract_keypoints(results):
    """Fixed-length 126-value vector: 21 landmarks x 3 (x,y,z) for LEFT hand
    + same for RIGHT hand. Missing hand = zeros. Uses handedness label (not
    just detection order) so left/right stay consistent across frames."""
    lh = np.zeros(21 * 3)
    rh = np.zeros(21 * 3)
    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handedness.classification[0].label
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            if label == "Left":
                lh = coords
            else:
                rh = coords
    return np.concatenate([lh, rh])


def run_countdown(cap, hands, seconds, label_text):
    """Shows a countdown overlay for `seconds` seconds. Returns False if the
    user pressed 'q' during the countdown (caller should quit)."""
    start = cv2.getTickCount()
    while True:
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        if results.multi_hand_landmarks:
            for hl in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        elapsed = (cv2.getTickCount() - start) / cv2.getTickFrequency()
        remaining = seconds - int(elapsed)
        if remaining <= 0:
            return True

        cv2.putText(frame, f"Get ready: {remaining}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)
        cv2.putText(frame, label_text, (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Data Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            return False


def record_one_clip(cap, hands, action, clip_index):
    """Records SEQUENCE_LENGTH frames and saves them. Returns False if user
    pressed 'q' mid-recording (caller should quit)."""
    window = []
    for frame_num in range(SEQUENCE_LENGTH):
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        if results.multi_hand_landmarks:
            for hl in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, "RECORDING", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
        cv2.putText(frame, f"{action} - clip {clip_index+1}/{NUM_SEQUENCES} - frame {frame_num+1}/{SEQUENCE_LENGTH}",
                    (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("Data Collection", frame)

        window.append(extract_keypoints(results))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            return False

    for frame_num, keypoints in enumerate(window):
        npy_path = os.path.join(DATA_PATH, action, str(clip_index), str(frame_num))
        np.save(npy_path, keypoints)
    return True


def main():
    for action in SIGNS:
        for sequence in range(NUM_SEQUENCES):
            os.makedirs(os.path.join(DATA_PATH, action, str(sequence)), exist_ok=True)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, 60)
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Requested 60 FPS - camera actually reports: {actual_fps} FPS")
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.5)

    sign_index = 0
    quit_all = False

    while cap.isOpened() and sign_index < len(SIGNS) and not quit_all:
        action = SIGNS[sign_index]

        # --- Idle screen: wait for 's' to auto-record ALL clips for this sign ---
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        if results.multi_hand_landmarks:
            for hl in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"Sign: {action}  (0/{NUM_SEQUENCES} done)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, "s = auto-record all clips   n = next sign   q = quit",
                    (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.imshow("Data Collection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            quit_all = True
            break

        elif key == ord('n'):
            sign_index += 1
            continue

        elif key == ord('s'):
            # --- Auto-record ALL clips for this sign, one after another ---
            for clip_index in range(NUM_SEQUENCES):
                label_text = f"{action} - clip {clip_index+1}/{NUM_SEQUENCES}"
                countdown_time = COUNTDOWN_SECONDS if clip_index == 0 else 1
                ok = run_countdown(cap, hands, countdown_time, label_text)
                if not ok:
                    quit_all = True
                    break

                ok = record_one_clip(cap, hands, action, clip_index)
                if not ok:
                    quit_all = True
                    break

            if quit_all:
                break

            # All clips for this sign done -> move to next sign automatically
            sign_index += 1

    cap.release()
    cv2.destroyAllWindows()
    print("Done. Data saved under:", DATA_PATH)


if __name__ == "__main__":
    main()