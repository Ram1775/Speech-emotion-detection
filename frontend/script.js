const startBtn = document.getElementById("startBtn");
const emotionEl = document.getElementById("emotion");
const statusEl = document.getElementById("status");

let socket;
let audioContext;
let processor;
let input;

startBtn.onclick = async () => {
    statusEl.innerText = "🔄 Connecting...";
    emotionEl.innerText = "🎭 Waiting for speech...";

    socket = new WebSocket("ws://127.0.0.1:8003/ws/audio");

    socket.onopen = async () => {
        statusEl.innerText = "🟢 Connected. Speak naturally.";

        audioContext = new AudioContext({ sampleRate: 16000 });
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

        input = audioContext.createMediaStreamSource(stream);
        processor = audioContext.createScriptProcessor(4096, 1, 1);

        input.connect(processor);
        processor.connect(audioContext.destination);

        processor.onaudioprocess = (e) => {
            const audioData = e.inputBuffer.getChannelData(0);
            const pcm16 = floatTo16BitPCM(audioData);
            if (socket.readyState === WebSocket.OPEN) {
                socket.send(pcm16);
            }
        };
    };

    socket.onmessage = (event) => {
        emotionEl.innerText = "🎭 Emotion: " + event.data;
        statusEl.innerText = "Listening...";
    };

    socket.onclose = () => {
        statusEl.innerText = "🔴 Disconnected.";
    };

    socket.onerror = () => {
        statusEl.innerText = "❌ Connection error.";
    };
};

function floatTo16BitPCM(float32Array) {
    const buffer = new ArrayBuffer(float32Array.length * 2);
    const view = new DataView(buffer);
    let offset = 0;
    for (let i = 0; i < float32Array.length; i++, offset += 2) {
        let s = Math.max(-1, Math.min(1, float32Array[i]));
        view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return buffer;
}
