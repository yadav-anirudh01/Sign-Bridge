"""
Shared settings across all scripts.
Edit SIGNS list to change what you're detecting - keep it small for a hackathon!
Mix of alphabet + common words as decided.
"""

# Alphabet subset - add more letters if you have time, but A-E is a safe demo set
ALPHABET_SIGNS = ["A", "B", "C", "D", "E"]

# Common words - starting with just these 3, add more once these work reliably
WORD_SIGNS = ["Hello", "ILoveYou", "Yes"]

SIGNS = ALPHABET_SIGNS + WORD_SIGNS

# --- Sequence/motion settings ---
DATA_PATH = "MP_Data"          # folder where landmark sequences get saved
SEQUENCE_LENGTH = 30            # frames per recorded sample (~1 sec at 30fps)
NUM_SEQUENCES = 35               # clips per sign - increased for better accuracy
                                 # (8 signs x 35 clips = 280 clips total to record)

# --- Model / recognition settings ---
MODEL_FILE = "sign_model.h5"
ACTIONS_FILE = "actions.npy"    # stores the label order used during training
COOLDOWN_SECONDS = 2.0          # gap between spoken outputs to avoid repeat-spam
CONFIDENCE_THRESHOLD = 0.7      # below this, treat as "no confident sign"