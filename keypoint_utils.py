"""
Shared helper: normalizes hand landmarks so the model learns the SHAPE of
the hand pose, not its position/size on screen. Without this, the model can
confuse signs when your hand is a bit closer/farther/left/right compared to
how you recorded it.

Used by BOTH train_model.py (applied to already-recorded raw data) and
recognize_and_speak.py (applied live, must match training exactly).
"""

import numpy as np


def normalize_hand(coords_63):
    """coords_63: flat array of 21 landmarks x (x,y,z) = 63 values.
    Returns a normalized version: centered on the wrist (landmark 0) and
    scaled so overall hand size doesn't matter. All-zero input (no hand
    detected) stays all-zero."""
    if not np.any(coords_63):
        return coords_63

    pts = coords_63.reshape(21, 3)
    wrist = pts[0].copy()
    pts = pts - wrist  # center on wrist

    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 1e-6:
        pts = pts / scale

    return pts.flatten()


def normalize_keypoints(keypoints_126):
    """keypoints_126: [left_hand(63), right_hand(63)] as saved by
    collect_data.py / extracted live. Normalizes each hand independently."""
    lh = keypoints_126[:63]
    rh = keypoints_126[63:]
    return np.concatenate([normalize_hand(lh), normalize_hand(rh)])