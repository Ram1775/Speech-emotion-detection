# backend/app/main.py

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import numpy as np

from .audio_utils import bytes_to_float32_array
from .wav2vec_inference import Wav2VecEmotionPredictor

app = FastAPI()

# ---------------- INIT MODEL ----------------
WAV2VEC_PREDICTOR = Wav2VecEmotionPredictor(device="cpu")
# -------------------------------------------


@app.get("/")
def root():
    return "Speech Emotion Detection backend"


@app.websocket("/ws/audio")
async def websocket_audio(websocket: WebSocket):
    await websocket.accept()
    print("🎙️ WebSocket client connected")

    try:
        while True:
            # Receive raw PCM bytes from frontend
            audio_bytes = await websocket.receive_bytes()

            # Convert bytes → float32 audio
            audio = bytes_to_float32_array(audio_bytes)

            # Predict emotion using Wav2Vec
            emotion = WAV2VEC_PREDICTOR.predict(audio)

            # Send result back to frontend
            await websocket.send_text(emotion)

    except WebSocketDisconnect:
        print("🔌 WebSocket client disconnected")

    except Exception as e:
        print("❌ Error:", e)
        await websocket.close()
