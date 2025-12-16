# backend/app/config.py
SAMPLE_RATE = 16000          # audio sample rate used for model
CHUNK_SECONDS = 1.0          # length (seconds) of each chunk processed
CHUNK_SAMPLES = int(SAMPLE_RATE * CHUNK_SECONDS)
MFCC_N_MELS = 40
EMOTION_CLASSES = ["neutral","calm","happy","sad","angry","fearful","disgust","surprised"]
MODEL_PATH = "../models/model.pt"
