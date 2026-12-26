import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ---------------------------------------------------------------------------
// Live Dynamic Curved OLED Visor Canvas (512x320)
// ---------------------------------------------------------------------------
const oledCanvas = document.createElement('canvas');
oledCanvas.width = 512;
oledCanvas.height = 320;
const oledCtx = oledCanvas.getContext('2d');
const oledTexture = new THREE.CanvasTexture(oledCanvas);
oledTexture.flipY = false;
oledTexture.colorSpace = THREE.SRGBColorSpace;
oledTexture.anisotropy = 4;

const EMO_COLORS = {
  idle: '#00e5ff',
  happy: '#00f5d4',
  excited: '#00ffff',
  listening: '#22d3ee',
  speaking: '#00e5ff',
  thinking: '#38bdf8',
  curious: '#00f0ff',
  concerned: '#ffb830',
  confused: '#7dd3fc',
  error: '#ff4d6d',
  sad: '#60a5fa',
  angry: '#ff5252',
  sleeping: '#0ea5e9',
  task_complete: '#34d399',
};

const liveState = {
  emotion: 'idle',
  blink_factor: 0,
  gaze_x: 0,
  gaze_y: 0,
  breath: 0,
  pulse: 0,
  speaking_level: 0,
  listening_level: 0,
  thinking_phase: 0,
  sleep_phase: 0,
  busy: false,
  mic_active: false,
};

function drawRoundRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.arcTo(x + w, y, x + w, y + h, rad);
  ctx.arcTo(x + w, y + h, x, y + h, rad);
  ctx.arcTo(x, y + h, x, y, rad);
  ctx.arcTo(x, y, x + w, y, rad);
  ctx.closePath();
}

function renderOledFace(t) {
  const w = oledCanvas.width;
  const h = oledCanvas.height;
  oledCtx.clearRect(0, 0, w, h);

  const emo = (liveState.emotion || 'idle').toLowerCase();
  const col = EMO_COLORS[emo] || '#00e5ff';

  const cx = w / 2 + liveState.gaze_x * 22;
  const cy = h / 2 + liveState.gaze_y * 14 - 8;
  const blinkScale = Math.max(0.08, 1.0 - (liveState.blink_factor || 0) * 0.92);

  let eyeW = 76;
  let eyeH = 104 * blinkScale;
  let gap = 74;

  if (emo === 'sleeping') eyeH = 18;
  else if (emo === 'excited' || emo === 'listening') { eyeW = 82; eyeH = 114 * blinkScale; }
  else if (emo === 'happy' || emo === 'task_complete') { eyeH = 88 * blinkScale; }

  oledCtx.save();
  oledCtx.shadowColor = col;
  oledCtx.shadowBlur = emo === 'sleeping' ? 14 : 34;
  oledCtx.fillStyle = col;

  for (const side of [-1, 1]) {
    const ex = cx + side * gap;
    let ey = cy;
    let hThis = eyeH;
    let tilt = 0;

    if (emo === 'curious' && side === 1) hThis *= 1.12;
    if (emo === 'angry') tilt = side * 0.24;
    if (emo === 'sad' || emo === 'concerned') tilt = side * -0.18;
    if (emo === 'confused') tilt = side === 1 ? -0.18 : 0.14;

    oledCtx.save();
    oledCtx.translate(ex, ey);
    oledCtx.rotate(tilt);

    drawRoundRect(oledCtx, -eyeW / 2, -hThis / 2, eyeW, hThis, Math.min(34, hThis * 0.46));
    oledCtx.fill();

    // Inner specular eye glint
    if (hThis > 28 && liveState.blink_factor < 0.45) {
      oledCtx.shadowBlur = 0;
      oledCtx.fillStyle = 'rgba(255, 255, 255, 0.72)';
      drawRoundRect(oledCtx, -eyeW * 0.26, -hThis * 0.32, eyeW * 0.28, hThis * 0.15, 8);
      oledCtx.fill();
      oledCtx.fillStyle = col;
      oledCtx.shadowBlur = 34;
    }

    // Cheek/smile bottom arch for happy / task_complete
    if ((emo === 'happy' || emo === 'excited' || emo === 'task_complete') && hThis > 24) {
      oledCtx.shadowBlur = 0;
      oledCtx.fillStyle = '#010408';
      oledCtx.beginPath();
      oledCtx.ellipse(0, hThis * 0.56, eyeW * 0.65, hThis * 0.42, 0, 0, Math.PI * 2);
      oledCtx.fill();
      oledCtx.fillStyle = col;
      oledCtx.shadowBlur = 34;
    }
    oledCtx.restore();
  }

  // Lower visor mouth / waveform indicator
  if (emo === 'speaking' || liveState.speaking_level > 0.05) {
    const lvl = Math.max(0.15, liveState.speaking_level);
    const bars = 9;
    for (let i = 0; i < bars; i++) {
      const dist = Math.abs(i - 4) / 4;
      const wave = 0.55 + 0.45 * Math.sin(t * 15 + i * 0.9);
      const bh = 6 + 30 * lvl * (1 - dist * 0.55) * wave;
      const bx = w / 2 + (i - 4) * 18 - 5;
      drawRoundRect(oledCtx, bx, cy + 84 - bh / 2, 10, bh, 5);
      oledCtx.fill();
    }
  } else if (emo === 'thinking' || liveState.busy) {
    for (let i = 0; i < 3; i++) {
      const wave = 0.5 + 0.5 * Math.sin(t * 6 - i * 0.9);
      oledCtx.beginPath();
      oledCtx.arc(w / 2 + (i - 1) * 28, cy + 84 - wave * 6, 5 + wave * 3, 0, Math.PI * 2);
      oledCtx.fill();
    }
  } else if (emo === 'sleeping') {
    oledCtx.font = 'bold 28px Consolas, monospace';
    const cycle = (t * 0.6) % 1;
    oledCtx.fillText('z', w / 2 + 125 + cycle * 14, cy - 35 - cycle * 24);
  }

  oledCtx.restore();
  oledTexture.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// Three.js Hardware WebGL2 Studio + UnrealBloomPass Scene
// ---------------------------------------------------------------------------
const canvas = document.getElementById('webgl-canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.18;

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.22;

const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 50);
camera.position.set(0.32, 0.34, 4.10);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.target.set(0, 0.14, 0);
controls.minDistance = 2.1;
controls.maxDistance = 6.5;
controls.maxPolarAngle = Math.PI * 0.72;

// Luxury Dark Obsidian Studio 3-Point Lighting
scene.add(new THREE.AmbientLight(0x4a6b82, 0.20));
const keyLight = new THREE.DirectionalLight(0xdbeafe, 0.85);
keyLight.position.set(2.8, 3.6, 3.2);
scene.add(keyLight);

const rimCyan = new THREE.PointLight(0x00e5ff, 2.2, 10);
rimCyan.position.set(-2.4, 1.2, -1.4);
scene.add(rimCyan);

const rimMagenta = new THREE.PointLight(0x0284c7, 1.4, 9);
rimMagenta.position.set(2.2, -0.5, -1.8);
scene.add(rimMagenta);

// Holographic Rotating Telemetry Rings on Floor
const floorGroup = new THREE.Group();
floorGroup.position.y = -0.92;
scene.add(floorGroup);

const ringGeo1 = new THREE.RingGeometry(0.62, 0.645, 72);
const ringMat1 = new THREE.MeshBasicMaterial({ color: 0x00e5ff, side: THREE.DoubleSide, transparent: true, opacity: 0.45 });
const holoRing1 = new THREE.Mesh(ringGeo1, ringMat1);
holoRing1.rotation.x = -Math.PI / 2;
floorGroup.add(holoRing1);

const ringGeo2 = new THREE.RingGeometry(0.86, 0.875, 72, 1, 0, Math.PI * 1.45);
const ringMat2 = new THREE.MeshBasicMaterial({ color: 0x0ea5e9, side: THREE.DoubleSide, transparent: true, opacity: 0.32 });
const holoRing2 = new THREE.Mesh(ringGeo2, ringMat2);
holoRing2.rotation.x = -Math.PI / 2;
floorGroup.add(holoRing2);

// Subtle Neural Particle Halo
const partCount = 110;
const partPos = new Float32Array(partCount * 3);
for (let i = 0; i < partCount; i++) {
  const ang = Math.random() * Math.PI * 2;
  const rad = 1.15 + Math.random() * 1.45;
  partPos[i * 3] = Math.cos(ang) * rad;
  partPos[i * 3 + 1] = (Math.random() - 0.5) * 2.1;
  partPos[i * 3 + 2] = Math.sin(ang) * rad;
}
const partGeo = new THREE.BufferGeometry();
partGeo.setAttribute('position', new THREE.BufferAttribute(partPos, 3));
const partMat = new THREE.PointsMaterial({ color: 0x00e5ff, size: 0.022, transparent: true, opacity: 0.55 });
const particles = new THREE.Points(partGeo, partMat);
scene.add(particles);

// Post-Processing Bloom Pipeline
const composer = new EffectComposer(renderer);
const renderPass = new RenderPass(scene, camera);
composer.addPass(renderPass);
const bloomPass = new UnrealBloomPass(new THREE.Vector2(800, 600), 0.56, 0.38, 0.85);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

// Load Rigged Blender 5.3 GLB Robot Model
let robotRoot = null;
let headGroup = null;
let bodyGroup = null;
const emissiveMats = [];

const gltfLoader = new GLTFLoader();
gltfLoader.load('/models/korusuke_robot.glb', (gltf) => {
  robotRoot = gltf.scene;
  scene.add(robotRoot);

  robotRoot.traverse((obj) => {
    if (obj.name === 'HeadGroup') headGroup = obj;
    if (obj.name === 'BodyGroup') bodyGroup = obj;
    if (obj.isMesh && obj.material) {
      if (obj.name.includes('VisorOLEDScreen') || (obj.material.name && obj.material.name.includes('VisorOLEDCanvas'))) {
        obj.material = new THREE.MeshBasicMaterial({
          map: oledTexture,
          transparent: true,
          side: THREE.DoubleSide,
          depthWrite: false,
          toneMapped: false,
        });
      } else if (obj.material.name && obj.material.name.includes('CyanNeonCore')) {
        obj.material.emissiveIntensity = 1.65;
        emissiveMats.push(obj.material);
      } else if (obj.material.name && obj.material.name.includes('ObsidianTitanium')) {
        obj.material.color.setHex(0x080c12);
        obj.material.roughness = 0.32;
        obj.material.metalness = 0.72;
        obj.material.envMapIntensity = 0.45;
      } else if (obj.material.name && obj.material.name.includes('BrushedGunmetal')) {
        obj.material.color.setHex(0x141b26);
        obj.material.roughness = 0.28;
        obj.material.metalness = 0.85;
        obj.material.envMapIntensity = 0.55;
      } else if (obj.material.name && obj.material.name.includes('SmokedGlassVisor')) {
        obj.material.color.setHex(0x020408);
        obj.material.roughness = 0.14;
        obj.material.metalness = 0.15;
        obj.material.clearcoat = 0.35;
        obj.material.envMapIntensity = 0.28;
      }
    }
  });
});

// Pointer Gaze Tracking inside Stage
const pointer = { x: 0, y: 0 };
canvas.addEventListener('pointermove', (ev) => {
  const rect = canvas.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
  pointer.y = -(((ev.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1);
});

function resizeStage() {
  const wrap = document.getElementById('stage-wrap');
  const w = Math.max(200, wrap.clientWidth);
  const h = Math.max(200, wrap.clientHeight);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
  composer.setSize(w, h);
  bloomPass.setSize(w, h);
}
window.addEventListener('resize', resizeStage);
new ResizeObserver(resizeStage).observe(document.getElementById('stage-wrap'));
resizeStage();

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = clock.getDelta();
  const t = clock.elapsedTime;

  renderOledFace(t);

  const emo = (liveState.emotion || 'idle').toLowerCase();
  const audioAmp = Math.max(liveState.listening_level || 0, liveState.speaking_level || 0);

  if (robotRoot) {
    // Anti-gravity floating breath
    robotRoot.position.y = Math.sin(t * 2.1) * 0.038 + (liveState.breath || 0) * 0.03;
  }

  if (headGroup) {
    let targetYaw = pointer.x * 0.24 + (liveState.gaze_x || 0) * 0.14;
    let targetPitch = -pointer.y * 0.14 - (liveState.gaze_y || 0) * 0.10;
    let targetRoll = 0;

    if (emo === 'curious') targetRoll = 0.20;
    else if (emo === 'confused') { targetRoll = -0.22; targetYaw -= 0.14; }
    else if (emo === 'thinking') { targetYaw += 0.18; targetPitch -= 0.12; }
    else if (emo === 'sleeping') { targetPitch = 0.28; }
    else if (emo === 'speaking') { targetPitch += Math.sin(t * 14) * (0.04 + audioAmp * 0.09); }
    else if (emo === 'happy' || emo === 'excited') { targetRoll = Math.sin(t * 3.5) * 0.06; }

    headGroup.rotation.y = THREE.MathUtils.lerp(headGroup.rotation.y, targetYaw, 0.09);
    headGroup.rotation.x = THREE.MathUtils.lerp(headGroup.rotation.x, targetPitch, 0.09);
    headGroup.rotation.z = THREE.MathUtils.lerp(headGroup.rotation.z, targetRoll, 0.09);
  }

  // Dynamic glowing cyan core intensity
  const targetColor = new THREE.Color(EMO_COLORS[emo] || '#00e5ff');
  const boost = 2.0 + audioAmp * 2.8 + (emo === 'excited' ? 0.8 : 0);
  for (const m of emissiveMats) {
    m.emissive.lerp(targetColor, 0.12);
    m.color.lerp(targetColor, 0.12);
    m.emissiveIntensity = THREE.MathUtils.lerp(m.emissiveIntensity, boost, 0.15);
  }
  rimCyan.color.lerp(targetColor, 0.1);

  holoRing1.rotation.z = t * 0.25;
  holoRing2.rotation.z = -t * 0.45;
  holoRing1.scale.setScalar(1 + audioAmp * 0.16);
  particles.rotation.y = t * 0.06;

  // Update footer EQ bars
  const bars = document.querySelectorAll('#eq-bars i');
  bars.forEach((b, idx) => {
    const hPx = 3 + Math.round((audioAmp * 14 + (liveState.busy ? 4 : 0)) * (0.5 + 0.5 * Math.sin(t * 14 + idx * 1.1)));
    b.style.height = `${Math.min(15, hPx)}px`;
  });

  controls.update();
  composer.render();
}
animate();

// ---------------------------------------------------------------------------
// Real-Time WebSocket Companion UI Controller
// ---------------------------------------------------------------------------
const chatEl = document.getElementById('chat-messages');
const chatInput = document.getElementById('chat-input');
const streamingBanner = document.getElementById('streaming-banner');
const streamingText = document.getElementById('streaming-text');
const btnCancel = document.getElementById('btn-cancel-turn');
const btnSend = document.getElementById('btn-send');
const btnPtt = document.getElementById('btn-ptt');
const btnEstop = document.getElementById('btn-estop');
const settingsModal = document.getElementById('settings-modal');
const settingsOutput = document.getElementById('settings-output');

let ws = null;
const cmdHistory = [];
let cmdHistIdx = 0;

function addMessage(role, text, emotion = '', pendingConf = []) {
  const card = document.createElement('div');
  card.className = `msg-card ${role === 'user' ? 'user' : 'assistant'}`;

  const meta = document.createElement('div');
  meta.className = 'msg-meta';
  meta.textContent = role === 'user' ? 'YOU' : `KORUSUKE · ${(emotion || 'ready').toUpperCase()}`;
  card.appendChild(meta);

  const body = document.createElement('div');
  body.textContent = text;
  card.appendChild(body);

  if (Array.isArray(pendingConf) && pendingConf.length > 0) {
    for (const cid of pendingConf) {
      const bar = document.createElement('div');
      bar.className = 'confirm-bar';
      const bOk = document.createElement('button');
      bOk.textContent = `Confirm (${cid})`;
      bOk.onclick = () => sendWs({ type: 'confirm', id: cid, approve: true });
      const bNo = document.createElement('button');
      bNo.className = 'reject';
      bNo.textContent = 'Cancel';
      bNo.onclick = () => sendWs({ type: 'confirm', id: cid, approve: false });
      bar.append(bOk, bNo);
      card.appendChild(bar);
    }
  }

  chatEl.appendChild(card);
  chatEl.scrollTop = chatEl.scrollHeight;
}

function sendWs(obj) {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws/ui`);
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'init') {
      chatEl.innerHTML = '';
      for (const h of msg.history || []) addMessage(h.role, h.text, h.emotion);
      if (msg.vram) document.getElementById('vram-sub').textContent = msg.vram;
    } else if (msg.type === 'frame') {
      Object.assign(liveState, msg.state || {});
      document.getElementById('emotion-badge').textContent = (liveState.emotion || 'idle').toUpperCase();
      const st = msg.status || {};
      document.getElementById('val-ai').textContent = (st.provider || 'ollama').toUpperCase();
      document.getElementById('val-tts').textContent = (st.tts || 'off').toUpperCase();
      document.getElementById('val-mic').textContent = (st.mic || 'off').toUpperCase();
      document.getElementById('val-pc').textContent = (st.pc_profile || 'standard').toUpperCase();
      document.getElementById('val-user').textContent = (st.user || 'owner').toUpperCase();

      btnPtt.classList.toggle('listening', !!msg.mic_listening);
      btnEstop.classList.toggle('active', !!msg.emergency_stopped);
      document.getElementById('audio-state-text').textContent = msg.mic_listening
        ? 'Listening... Speak now (click mic or press F10 to stop)'
        : liveState.busy
          ? 'Thinking & executing...'
          : 'Ready · Drag to orbit 3D · Scroll to zoom · F10 Talk';

      if (msg.streaming_text || liveState.busy) {
        streamingBanner.classList.remove('hidden');
        streamingText.textContent = msg.streaming_text ? `${msg.streaming_text}...` : 'Thinking...';
        btnCancel.classList.remove('hidden');
      } else {
        streamingBanner.classList.add('hidden');
        btnCancel.classList.add('hidden');
      }

      document.querySelectorAll('#expression-strip button').forEach((b) => {
        b.classList.toggle('active', b.dataset.emo === liveState.emotion);
      });
    } else if (msg.type === 'turn_result') {
      addMessage('assistant', msg.reply, msg.emotion, msg.pending_confirmations || []);
    } else if (msg.type === 'slash_output') {
      settingsOutput.textContent = msg.reply;
      if (msg.vram) document.getElementById('vram-sub').textContent = msg.vram;
    }
  };
  ws.onclose = () => setTimeout(connectWs, 1200);
}
connectWs();

document.getElementById('chat-form').addEventListener('submit', (e) => {
  e.preventDefault();
  const txt = chatInput.value.trim();
  if (!txt) return;
  cmdHistory.push(txt);
  cmdHistIdx = cmdHistory.length;
  chatInput.value = '';
  if (txt.toLowerCase() === '/clear') chatEl.innerHTML = '';
  addMessage('user', txt);
  sendWs({ type: 'chat', text: txt });
});

chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'ArrowUp' && cmdHistIdx > 0) {
    cmdHistIdx--;
    chatInput.value = cmdHistory[cmdHistIdx];
    e.preventDefault();
  } else if (e.key === 'ArrowDown') {
    if (cmdHistIdx < cmdHistory.length - 1) {
      cmdHistIdx++;
      chatInput.value = cmdHistory[cmdHistIdx];
    } else {
      cmdHistIdx = cmdHistory.length;
      chatInput.value = '';
    }
    e.preventDefault();
  }
});

document.querySelectorAll('#quick-chips button').forEach((b) => {
  b.addEventListener('click', () => {
    const cmd = b.dataset.cmd;
    addMessage('user', cmd);
    sendWs({ type: 'chat', text: cmd });
  });
});

document.querySelectorAll('#expression-strip button').forEach((b) => {
  b.addEventListener('click', () => sendWs({ type: 'emotion', emotion: b.dataset.emo }));
});

document.getElementById('btn-reset-cam').addEventListener('click', () => {
  camera.position.set(0.32, 0.34, 4.10);
  controls.target.set(0, 0.14, 0);
  controls.update();
});

document.getElementById('btn-fullscreen-stage').addEventListener('click', () => {
  document.getElementById('app').classList.toggle('stage-fullscreen');
  setTimeout(resizeStage, 50);
});

document.getElementById('btn-settings').addEventListener('click', () => settingsModal.classList.toggle('hidden'));
document.getElementById('btn-close-settings').addEventListener('click', () => settingsModal.classList.add('hidden'));
document.getElementById('btn-clear-chat').addEventListener('click', () => { chatEl.innerHTML = ''; });
btnPtt.addEventListener('click', () => sendWs({ type: 'ptt' }));
btnCancel.addEventListener('click', () => sendWs({ type: 'cancel' }));
btnEstop.addEventListener('click', () => {
  const engage = !btnEstop.classList.contains('active');
  sendWs({ type: 'estop', engaged: engage });
});

document.querySelectorAll('.set-btn[data-slash]').forEach((b) => {
  b.addEventListener('click', () => sendWs({ type: 'slash', cmd: b.dataset.slash }));
});
document.getElementById('btn-toggle-mic').addEventListener('click', () => sendWs({ type: 'toggle_mic' }));
document.getElementById('btn-toggle-tts').addEventListener('click', () => sendWs({ type: 'toggle_tts' }));

window.addEventListener('keydown', (e) => {
  if (e.key === 'F10') { e.preventDefault(); sendWs({ type: 'ptt' }); }
  else if (e.key === 'F11') { e.preventDefault(); sendWs({ type: 'toggle_mic' }); }
  else if (e.key === 'F12') {
    e.preventDefault();
    document.getElementById('app').classList.toggle('stage-fullscreen');
    setTimeout(resizeStage, 50);
  } else if (e.ctrlKey && e.key === ',') {
    e.preventDefault();
    settingsModal.classList.toggle('hidden');
  } else if ((e.key === 'r' || e.key === 'R') && document.activeElement !== chatInput) {
    camera.position.set(0.32, 0.34, 4.10);
    controls.target.set(0, 0.14, 0);
    controls.update();
  }
});
