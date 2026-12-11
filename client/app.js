// Browser client: captures mic + webcam and streams them to the server over one WebSocket.
// Binary message = [1 byte type][8 byte float64 LE timestamp ms][payload]  (see server/app/protocol.py)

const CONFIG = {
  wsUrl: `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`,
  videoFps: 5,                  // frames/second sent to the server (Phase 2 filters further)
  videoWidth: 640,              // frames are scaled to this width before JPEG encoding
  jpegQuality: 0.7,
  maxBufferedBytes: 256 * 1024, // skip video frames if the socket is backed up (audio always goes)
  pingMs: 2000,
};

const MSG_AUDIO_IN = 0x01, MSG_VIDEO_IN = 0x02;
const $ = (id) => document.getElementById(id);

// ---------------------------------------------------------------- transport
class Transport {
  constructor(url, onMessage, onStatus) {
    this.url = url; this.onMessage = onMessage; this.onStatus = onStatus;
    this.ws = null; this.backoff = 500; this.reconnects = 0; this.closedByUser = false;
    this.pingTimer = null;
  }
  connect() {
    this.closedByUser = false;
    this.onStatus('wait', 'connecting…');
    const ws = new WebSocket(this.url);
    ws.binaryType = 'arraybuffer';
    ws.onopen = () => {
      this.backoff = 500;
      this.onStatus('on', 'connected');
      this.sendJson({ type: 'hello', userAgent: navigator.userAgent, videoFps: CONFIG.videoFps });
      this.pingTimer = setInterval(() => this.sendJson({ type: 'ping', t: performance.now() }), CONFIG.pingMs);
    };
    ws.onmessage = (e) => this.onMessage(e.data);
    ws.onclose = () => {
      clearInterval(this.pingTimer);
      if (this.closedByUser) { this.onStatus('off', 'disconnected'); return; }
      // automatic reconnect with exponential backoff (0.5s, 1s, 2s … max 8s)
      this.reconnects++;
      $('sRecon').textContent = this.reconnects;
      this.onStatus('wait', `reconnecting in ${this.backoff} ms…`);
      setTimeout(() => this.connect(), this.backoff);
      this.backoff = Math.min(this.backoff * 2, 8000);
    };
    ws.onerror = () => ws.close();
    this.ws = ws;
  }
  get open() { return this.ws && this.ws.readyState === WebSocket.OPEN; }
  sendJson(obj) { if (this.open) this.ws.send(JSON.stringify(obj)); }
  sendBinary(type, payload) {
    if (!this.open) return false;
    const buf = new ArrayBuffer(9 + payload.byteLength);
    const dv = new DataView(buf);
    dv.setUint8(0, type);
    dv.setFloat64(1, Date.now(), true);
    new Uint8Array(buf, 9).set(new Uint8Array(payload));
    this.ws.send(buf);
    return true;
  }
  close() { this.closedByUser = true; if (this.ws) this.ws.close(); }
}

// ---------------------------------------------------------------- UI helpers
function setStatus(kind, text) { $('connDot').className = `dot ${kind}`; $('connText').textContent = text; }
function logEvent(text, cls = '') {
  const li = document.createElement('li');
  li.className = cls;
  li.textContent = `${new Date().toLocaleTimeString()}  ${text}`;
  $('log').prepend(li);
  while ($('log').children.length > 200) $('log').lastChild.remove();
}

let clientSkipped = 0;

function onServerMessage(data) {
  if (typeof data !== 'string') return;          // binary audio arrives from Phase 3 onwards
  const m = JSON.parse(data);
  switch (m.type) {
    case 'pong':
      $('sRtt').textContent = `${(performance.now() - m.t).toFixed(1)} ms`;
      break;
    case 'vad_prob':
      $('vadBar').style.width = `${Math.round(m.p * 100)}%`;
      break;
    case 'speech_start':
      $('speakBadge').textContent = 'speaking'; $('speakBadge').classList.add('speaking');
      logEvent(`speech_start  @${m.audio_ms} ms  (confirmed after ${m.detect_delay_ms} ms)`, 'start');
      break;
    case 'speech_end':
      $('speakBadge').textContent = 'silent'; $('speakBadge').classList.remove('speaking');
      logEvent(`speech_end    utterance ${m.duration_ms} ms, end detected after ${m.detect_delay_ms} ms silence${m.forced ? ' (forced)' : ''}`, 'end');
      break;
    case 'stats':
      $('sAfps').textContent = m.audio_fps;
      $('sAkbps').textContent = m.audio_kbps;
      $('sVfps').textContent = m.video_fps;
      $('sVkbps').textContent = m.video_kbps;
      $('sDrop').textContent = `${m.audio_dropped} / ${m.video_dropped} / ${clientSkipped}`;
      $('sVad').textContent = `${m.vad_ms_mean} / ${m.vad_ms_max} ms`;
      clientSkipped = 0;
      break;
    case 'session':
      logEvent(`session ${m.id} started`);
      $('vadThresh').style.left = `${m.vad.start_threshold * 100}%`;
      break;
    case 'error':
      logEvent(`server error: ${m.reason}`, 'err');
      break;
  }
}

// ---------------------------------------------------------------- media capture
let transport, stream, audioCtx, workletNode, videoTimer;

async function start() {
  $('startBtn').disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
    });
  } catch (err) {
    logEvent(`camera/mic permission failed: ${err.message}`, 'err');
    $('startBtn').disabled = false;
    return;
  }
  $('preview').srcObject = stream;

  transport = new Transport(CONFIG.wsUrl, onServerMessage, setStatus);
  transport.connect();

  // --- audio: mic -> AudioWorklet (16 kHz PCM16, 512-sample frames) -> socket
  audioCtx = new AudioContext();
  await audioCtx.audioWorklet.addModule('audio-worklet.js');
  const src = audioCtx.createMediaStreamSource(stream);
  workletNode = new AudioWorkletNode(audioCtx, 'pcm-capture', {
    processorOptions: { targetRate: 16000, frameSize: 512 },
  });
  workletNode.port.onmessage = (e) => transport.sendBinary(MSG_AUDIO_IN, e.data);
  src.connect(workletNode);   // not connected to speakers: we don't want to hear ourselves
  logEvent(`audio capture at ${audioCtx.sampleRate} Hz -> 16000 Hz`);

  // --- video: draw to canvas at CONFIG.videoFps, JPEG-encode, send
  const video = $('preview');
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  let encoding = false;
  videoTimer = setInterval(() => {
    if (!video.videoWidth || encoding || !transport.open) return;
    if (transport.ws.bufferedAmount > CONFIG.maxBufferedBytes) { clientSkipped++; return; } // backpressure
    const scale = CONFIG.videoWidth / video.videoWidth;
    canvas.width = CONFIG.videoWidth;
    canvas.height = Math.round(video.videoHeight * scale);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    encoding = true;
    canvas.toBlob(async (blob) => {
      encoding = false;
      if (blob) transport.sendBinary(MSG_VIDEO_IN, await blob.arrayBuffer());
    }, 'image/jpeg', CONFIG.jpegQuality);
  }, 1000 / CONFIG.videoFps);

  $('stopBtn').disabled = false;
}

function stop() {
  clearInterval(videoTimer);
  if (workletNode) workletNode.disconnect();
  if (audioCtx) audioCtx.close();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (transport) transport.close();
  $('startBtn').disabled = false;
  $('stopBtn').disabled = true;
  logEvent('stopped');
}

$('startBtn').onclick = start;
$('stopBtn').onclick = stop;
