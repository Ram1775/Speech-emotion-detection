// frontend/client.js
const WS_URL = (location.hostname ? `ws://${location.hostname}:8000` : "ws://localhost:8000") + "/ws/audio";
const CHUNK_SECONDS = 1.0;
const SAMPLE_RATE = 16000; // must match backend

let ws;
let audioContext;
let processor;
let stream;
let socketOpen = false;

const logEl = document.getElementById("log");
function log(msg){
  logEl.textContent = new Date().toLocaleTimeString() + " — " + msg + "\n" + logEl.textContent;
}

document.getElementById("start").addEventListener("click", async () => {
  await startStreaming();
});
document.getElementById("stop").addEventListener("click", async () => {
  stopStreaming();
});

async function startStreaming(){
  if (socketOpen) {
    log("Already streaming");
    return;
  }
  ws = new WebSocket(WS_URL);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    socketOpen = true;
    document.getElementById("s").textContent = "connected";
    document.getElementById("start").disabled = true;
    document.getElementById("stop").disabled = false;
    log("WebSocket opened");
  };
  ws.onmessage = (evt) => {
    try {
      const obj = JSON.parse(evt.data);
      if (obj.error) {
        log("Server error: " + obj.error);
      } else {
        log(`Prediction: ${obj.label} (${(obj.score*100).toFixed(1)}%)`);
      }
    } catch(e) {
      console.error(e);
    }
  };
  ws.onclose = () => {
    socketOpen = false;
    document.getElementById("s").textContent = "disconnected";
    document.getElementById("start").disabled = false;
    document.getElementById("stop").disabled = true;
    log("WebSocket closed");
  };

  // get user media and create AudioWorklet / ScriptProcessor
  stream = await navigator.mediaDevices.getUserMedia({ audio: true, video: false });
  audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: SAMPLE_RATE });
  const source = audioContext.createMediaStreamSource(stream);

  // Use ScriptProcessorNode for simplicity (deprecated in some contexts but still widely available).
  const bufferSize = 4096;
  processor = audioContext.createScriptProcessor(bufferSize, 1, 1);

  // We'll accumulate samples until we have CHUNK_SECONDS worth, then send
  const targetSamples = Math.floor(CHUNK_SECONDS * SAMPLE_RATE);
  let buffer = new Float32Array(0);

  processor.onaudioprocess = (e) => {
    const input = e.inputBuffer.getChannelData(0);
    // copy to new Float32Array
    const tmp = new Float32Array(buffer.length + input.length);
    tmp.set(buffer, 0);
    tmp.set(input, buffer.length);
    buffer = tmp;
    if (buffer.length >= targetSamples && socketOpen) {
      const sendBuf = buffer.slice(0, targetSamples);
      // Truncate remaining to new buffer
      buffer = buffer.slice(targetSamples);
      // send raw Float32Array as binary
      ws.send(sendBuf.buffer);
    }
  };

  source.connect(processor);
  processor.connect(audioContext.destination); // required in many browsers
  log("Started audio capture");
}

function stopStreaming(){
  if (processor) {
    processor.disconnect();
    processor.onaudioprocess = null;
    processor = null;
  }
  if (audioContext) {
    audioContext.close();
    audioContext = null;
  }
  if (stream) {
    stream.getTracks().forEach(t => t.stop());
    stream = null;
  }
  if (ws && socketOpen) {
    ws.close();
  }
  document.getElementById("s").textContent = "idle";
  document.getElementById("start").disabled = false;
  document.getElementById("stop").disabled = true;
  log("Stopped streaming");
}
