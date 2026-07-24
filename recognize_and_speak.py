"""
STEP 3: Live Recognition + Speech Output (Trigger-based, matches training exactly)
--------------------------------------------------------------------------------------
Run this AFTER train_model.py has produced sign_model.h5 + actions.npy.

WHY THIS VERSION IS DIFFERENT:
Continuous "always watching" recognition tends to confuse static/held signs
(like a fist or a resting pose) because ANY 30-frame window full of a held
position matches confidently - even during transitions between signs. Since
training data was collected as clean, separate 30-frame clips (not a
continuous stream), this version matches that exactly: you trigger a
recording, perform ONE sign fully, and get ONE prediction. Much more
reliable, and better for a live demo/presentation too.

HOW TO RUN:
    python recognize_and_speak.py

CONTROLS:
    - Press SPACE -> starts a short countdown, then records one sign
                      (30 frames), predicts it, shows + speaks the result.
    - Press 'c'   -> clear the sentence log on screen
    - Press 'q'   -> quit
"""

import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
from tensorflow.keras.models import load_model
from config import MODEL_FILE, ACTIONS_FILE, SEQUENCE_LENGTH, CONFIDENCE_THRESHOLD

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

model = load_model(MODEL_FILE)
actions = np.load(ACTIONS_FILE)

engine = pyttsx3.init()
engine.setProperty("rate", 160)

TRIGGER_COUNTDOWN = 2  # seconds to get ready after pressing SPACE


def speak(text):
    engine.say(text)
    engine.runAndWait()


def extract_keypoints(results):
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


def draw_frame(frame, hands_module_results):
    if hands_module_results.multi_hand_landmarks:
        for hl in hands_module_results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)


def main():
    cap = cv2.VideoCapture(0)
    hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7, min_tracking_confidence=0.5)

    sentence = []

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        draw_frame(frame, results)

        cv2.putText(frame, "SPACE = sign now   c = clear   q = quit",
                    (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(frame, " ".join(sentence), (10, frame.shape[0] - 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Sign Language Recognition", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key == ord('c'):
            sentence = []

        elif key == ord(' '):
            # --- Countdown ---
            start = cv2.getTickCount()
            quit_now = False
            while True:
                success, frame = cap.read()
                if not success:
                    continue
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
                draw_frame(frame, results)

                elapsed = (cv2.getTickCount() - start) / cv2.getTickFrequency()
                remaining = TRIGGER_COUNTDOWN - int(elapsed)
                if remaining <= 0:
                    break
                cv2.putText(frame, f"Get ready: {remaining}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)
                cv2.imshow("Sign Language Recognition", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    quit_now = True
                    break

            if quit_now:
                break

            # --- Record exactly SEQUENCE_LENGTH frames (same as training clips) ---
            window = []
            for frame_num in range(SEQUENCE_LENGTH):
                success, frame = cap.read()
                if not success:
                    continue
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
                draw_frame(frame, results)

                cv2.putText(frame, "RECORDING", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)
                cv2.putText(frame, f"frame {frame_num+1}/{SEQUENCE_LENGTH}", (10, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imshow("Sign Language Recognition", frame)

                window.append(extract_keypoints(results))

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    quit_now = True
                    break

            if quit_now:
                break

            # --- Predict ---
            input_seq = np.expand_dims(np.array(window), axis=0)
            probs = model.predict(input_seq, verbose=0)[0]
            best_idx = np.argmax(probs)
            confidence = probs[best_idx]
            label = actions[best_idx]

            if confidence >= CONFIDENCE_THRESHOLD:
                sentence.append(str(label))
                sentence = sentence[-8:]
                speak(str(label))
                result_text = f"{label} ({confidence*100:.0f}%)"
                color = (0, 255, 0)
            else:
                result_text = f"Not sure ({confidence*100:.0f}%)"
                color = (0, 0, 255)

            # Show result for a moment before going back to idle
            success, frame = cap.read()
            if success:
                frame = cv2.flip(frame, 1)
                cv2.putText(frame, result_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)
                cv2.imshow("Sign Language Recognition", frame)
                cv2.waitKey(1200)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()