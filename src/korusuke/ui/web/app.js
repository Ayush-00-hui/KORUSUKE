import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ---------------------------------------------------------------------------
// Spring-Damper Physics Helper for Organic Pixar/Desktop-Robot Motion
// ---------------------------------------------------------------------------
function makeSpring(initial = 0) {
  return { val: initial, vel: 0 };
}

function stepSpring(s, target, dt, stiffness = 110, damping = 14) {
  const clampedDt = Math.min(0.05, Math.max(0.001, dt));
  const force = (target - s.val) * stiffness;
  s.vel = (s.vel + force * clampedDt) * Math.exp(-damping * clampedDt);
  s.val += s.vel * clampedDt;
  return s.val;
}

// ---------------------------------------------------------------------------
// Expressive 512x320 OLED Curved Visor Canvas (Luxury Ice-Blue & Warm Accents)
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
  idle: '#8be0ff',
  happy: '#7dd3fc',
  excited: '#bae6fd',
  listening: '#38bdf8',
  speaking: '#93c5fd',
  thinking: '#7dd3fc',
  curious: '#a5f3fc',
  concerned: '#fbbf24',
  confused: '#7dd3fc',
  error: '#fb7185',
  sad: '#60a5fa',
  angry: '#fb7185',
  sleeping: '#38bdf8',
  task_complete: '#6ee7b7',
};

const STATE_LABELS = {
  idle: 'Ready',
  happy: 'Happy',
  excited: 'Excited',
  listening: 'Listening',
  speaking: 'Speaking',
  thinking: 'Thinking',
  curious: 'Curious',
  concerned: 'Check',
  confused: 'Unsure',
  error: 'Error',
  sad: 'Low',
  angry: 'Alert',
  sleeping: 'Resting',
  task_complete: 'Done',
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

let patReactTimer = 0; // playful reaction spring boost when clicked!
let bootTimer = 0;
let saccadeTimer = 0;
let saccadeX = 0;
let saccadeY = 0;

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

function renderOledFace(t, pointer) {
  const w = oledCanvas.width;
  const h = oledCanvas.height;
  oledCtx.clearRect(0, 0, w, h);

  const emo = patReactTimer > 0 ? 'happy' : (liveState.emotion || 'idle').toLowerCase();
  const col = EMO_COLORS[emo] || '#8be0ff';

  const cx = w / 2 + (liveState.gaze_x * 16 + pointer.x * 18 + saccadeX * 10);
  const cy = h / 2 + (liveState.gaze_y * 10 - pointer.y * 10 + saccadeY * 6) - 6;

  // Smooth blink + natural micro-squint
  const blinkScale = Math.max(0.08, 1.0 - (liveState.blink_factor || 0) * 0.92);
  let eyeW = 72;
  let eyeH = 96 * blinkScale;
  let gap = 74;

  if (emo === 'sleeping') eyeH = 14;
  else if (emo === 'listening') { eyeW = 76; eyeH = 108 * blinkScale; }
  else if (emo === 'excited') { eyeW = 78; eyeH = 104 * blinkScale; }
  else if (emo === 'happy' || emo === 'task_complete') { eyeH = 82 * blinkScale; }

  oledCtx.save();
  oledCtx.shadowColor = col;
  oledCtx.shadowBlur = emo === 'sleeping' ? 10 : 28;
  oledCtx.fillStyle = col;

  for (const side of [-1, 1]) {
    const ex = cx + side * gap;
    let hThis = eyeH;
    let tilt = 0;

    if (emo === 'curious' && side === 1) hThis *= 1.14;
    if (emo === 'angry' || emo === 'error') tilt = side * 0.22;
    if (emo === 'sad' || emo === 'concerned') tilt = side * -0.18;
    if (emo === 'confused') tilt = side === 1 ? -0.18 : 0.14;

    oledCtx.save();
    oledCtx.translate(ex, cy);
    oledCtx.rotate(tilt);

    drawRoundRect(oledCtx, -eyeW / 2, -hThis / 2, eyeW, hThis, Math.min(34, hThis * 0.48));
    oledCtx.fill();

    // Soft glass eye glint
    if (hThis > 26 && liveState.blink_factor < 0.45) {
      oledCtx.shadowBlur = 0;
      oledCtx.fillStyle = 'rgba(255, 255, 255, 0.78)';
      drawRoundRect(oledCtx, -eyeW * 0.24, -hThis * 0.30, eyeW * 0.24, hThis * 0.14, 7);
      oledCtx.fill();
      oledCtx.fillStyle = col;
      oledCtx.shadowBlur = 28;
    }

    // Happy / Task-Complete crescent cheek arch
    if ((emo === 'happy' || emo === 'excited' || emo === 'task_complete') && hThis > 22) {
      oledCtx.shadowBlur = 0;
      oledCtx.fillStyle = '#020408';
      oledCtx.beginPath();
      oledCtx.ellipse(0, hThis * 0.56, eyeW * 0.68, hThis * 0.42, 0, 0, Math.PI * 2);
      oledCtx.fill();
      oledCtx.fillStyle = col;
      oledCtx.shadowBlur = 28;
    }
    oledCtx.restore();
  }

  // Minimal mouth / equalizer expression
  if (emo === 'speaking' || liveState.speaking_level > 0.05) {
    const lvl = Math.max(0.18, liveState.speaking_level);
    const bars = 7;
    for (let i = 0; i < bars; i++) {
      const dist = Math.abs(i - 3) / 3;
      const wave = 0.52 + 0.48 * Math.sin(t * 16 + i * 0.95);
      const bh = 6 + 26 * lvl * (1 - dist * 0.5) * wave;
      drawRoundRect(oledCtx, w / 2 + (i - 3) * 18 - 4.5, cy + 82 - bh / 2, 9, bh, 4.5);
      oledCtx.fill();
    }
  } else if (emo === 'thinking' || liveState.busy) {
    for (let i = 0; i < 3; i++) {
      const wave = 0.5 + 0.5 * Math.sin(t * 6.5 - i * 0.95);
      oledCtx.beginPath();
      oledCtx.arc(w / 2 + (i - 1) * 24, cy + 82 - wave * 5, 4 + wave * 2.5, 0, Math.PI * 2);
      oledCtx.fill();
    }
  } else if (emo === 'happy' || emo === 'task_complete') {
    oledCtx.strokeStyle = col;
    oledCtx.lineWidth = 6;
    oledCtx.lineCap = 'round';
    oledCtx.beginPath();
    oledCtx.arc(w / 2, cy + 72, 22, 0.2 * Math.PI, 0.8 * Math.PI);
    oledCtx.stroke();
  }

  oledCtx.restore();
  oledTexture.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// Luxury Minimal Studio WebGL2 Scene
// ---------------------------------------------------------------------------
const canvas = document.getElementById('webgl-canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.24;

const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 50);
camera.position.set(0.28, 0.28, 3.85);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.target.set(0, 0.16, 0);
controls.minDistance = 2.2;
controls.maxDistance = 6.0;
controls.maxPolarAngle = Math.PI * 0.70;

// Clean Overhead Key + Soft Ice Rim Lighting (Zero Garish Neon)
scene.add(new THREE.AmbientLight(0x94a3b8, 0.28));
const keyLight = new THREE.DirectionalLight(0xf8fafc, 1.15);
keyLight.position.set(2.4, 3.8, 3.2);
scene.add(keyLight);

const rimIce = new THREE.PointLight(0x7dd3fc, 2.2, 10);
rimIce.position.set(-2.3, 1.3, -1.3);
scene.add(rimIce);

const rimWarm = new THREE.PointLight(0xf59e0b, 0.55, 8);
rimWarm.position.set(2.4, -0.4, -1.4);
scene.add(rimWarm);

// Minimal Studio Stage Floor Ring (Single Soft Pedestal Halo — No Busy Grid)
const floorRingGeo = new THREE.RingGeometry(0.56, 0.575, 72);
const floorRingMat = new THREE.MeshBasicMaterial({ color: 0x7dd3fc, side: THREE.DoubleSide, transparent: true, opacity: 0.22 });
const floorRing = new THREE.Mesh(floorRingGeo, floorRingMat);
floorRing.position.y = -0.90;
floorRing.rotation.x = -Math.PI / 2;
scene.add(floorRing);

// Post-Processing: Crisp Subtle Luxury Bloom (Threshold 0.86 -> Only Real Lights Glow)
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloomPass = new UnrealBloomPass(new THREE.Vector2(800, 600), 0.48, 0.36, 0.86);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

// Load Rigged Blender 5.3 GLB & Track Articulated Parts
let robotRoot = null;
let headGroup = null;
let bodyGroup = null;
let finLeft = null;
let finRight = null;
let hoverRing = null;
const emissiveMats = [];

const gltfLoader = new GLTFLoader();
gltfLoader.load('/models/korusuke_robot.glb', (gltf) => {
  robotRoot = gltf.scene;
  robotRoot.scale.setScalar(0.86); // gentle boot spring scale-in
  scene.add(robotRoot);

  robotRoot.traverse((obj) => {
    if (obj.name === 'HeadGroup') headGroup = obj;
    if (obj.name === 'BodyGroup') bodyGroup = obj;
    if (obj.name.includes('FloatingFin_-1')) finLeft = obj;
    if (obj.name.includes('FloatingFin_1')) finRight = obj;
    if (obj.name.includes('HoverBaseRing')) hoverRing = obj;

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
        obj.material.color.set('#7dd3fc');
        obj.material.emissive.set('#7dd3fc');
        obj.material.emissiveIntensity = 1.45;
        emissiveMats.push(obj.material);
      } else if (obj.material.name && obj.material.name.includes('ObsidianTitanium')) {
        // Satin Matte Graphite-Obsidian Titanium
        obj.material.color.setHex(0x0b0f16);
        obj.material.roughness = 0.34;
        obj.material.metalness = 0.72;
        obj.material.envMapIntensity = 0.42;
      } else if (obj.material.name && obj.material.name.includes('BrushedGunmetal')) {
        obj.material.color.setHex(0x1b2330);
        obj.material.roughness = 0.28;
        obj.material.metalness = 0.86;
        obj.material.envMapIntensity = 0.50;
      } else if (obj.material.name && obj.material.name.includes('SmokedGlassVisor')) {
        obj.material.color.setHex(0x020408);
        obj.material.roughness = 0.14;
        obj.material.metalness = 0.15;
        obj.material.clearcoat = 0.40;
        obj.material.envMapIntensity = 0.28;
      }
    }
  });
});

// Pointer Gaze + Friendly Click/Pat Reaction
const pointer = { x: 0, y: 0 };
let downPos = null;
canvas.addEventListener('pointermove', (ev) => {
  const rect = canvas.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
  pointer.y = -(((ev.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1);
});
canvas.addEventListener('pointerdown', (ev) => { downPos = { x: ev.clientX, y: ev.clientY }; });
canvas.addEventListener('pointerup', (ev) => {
  if (downPos) {
    const dist = Math.hypot(ev.clientX - downPos.x, ev.clientY - downPos.y);
    if (dist < 5) patReactTimer = 1.6; // quick tap triggers joyful bounce + happy eyes!
  }
  downPos = null;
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

// Spring Physics States
const spYaw = makeSpring(0);
const spPitch = makeSpring(0);
const spRoll = makeSpring(0);
const spHoverY = makeSpring(0);
const spScale = makeSpring(0.86);
const spFinSpread = makeSpring(0);

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = clock.getDelta();
  const t = clock.elapsedTime;
  bootTimer += dt;
  if (patReactTimer > 0) patReactTimer = Math.max(0, patReactTimer - dt);

  // Subtle natural eye micro-saccades when idle/thinking
  saccadeTimer -= dt;
  if (saccadeTimer <= 0) {
    saccadeTimer = 1.6 + Math.random() * 2.4;
    saccadeX = (Math.random() - 0.5) * 0.45;
    saccadeY = (Math.random() - 0.5) * 0.30;
  }

  renderOledFace(t, pointer);

  const emo = patReactTimer > 0 ? 'happy' : (liveState.emotion || 'idle').toLowerCase();
  const audioAmp = Math.max(liveState.listening_level || 0, liveState.speaking_level || 0);

  // Expressive spring target poses
  let tgtYaw = pointer.x * 0.28 + (liveState.gaze_x || 0) * 0.14;
  let tgtPitch = -pointer.y * 0.15 - (liveState.gaze_y || 0) * 0.10;
  let tgtRoll = 0;
  let tgtFin = 0;

  if (emo === 'curious') {
    tgtRoll = 0.22;
    tgtPitch -= 0.06;
    tgtFin = 0.18;
  } else if (emo === 'confused') {
    tgtRoll = -0.22;
    tgtYaw -= 0.16;
    tgtFin = -0.06;
  } else if (emo === 'thinking') {
    tgtYaw += 0.20 + Math.sin(t * 1.4) * 0.05;
    tgtPitch -= 0.14;
    tgtFin = 0.08;
  } else if (emo === 'sleeping') {
    tgtPitch = 0.30 + Math.sin(t * 0.9) * 0.03;
    tgtFin = -0.14;
  } else if (emo === 'listening') {
    tgtPitch -= 0.08;
    tgtRoll = Math.sin(t * 2.2) * 0.04;
    tgtFin = 0.12 + audioAmp * 0.25;
  } else if (emo === 'speaking') {
    tgtPitch += Math.sin(t * 12) * (0.04 + audioAmp * 0.10);
    tgtRoll = Math.sin(t * 4.5) * 0.05;
    tgtFin = 0.10 + audioAmp * 0.30;
  } else if (emo === 'happy' || emo === 'excited' || emo === 'task_complete') {
    tgtPitch -= 0.06 + Math.abs(Math.sin(t * 5.2)) * 0.08;
    tgtRoll = Math.sin(t * 3.8) * 0.09;
    tgtFin = 0.28 + Math.sin(t * 7.0) * 0.08;
  }

  const hoverTarget = Math.sin(t * 1.9) * 0.042 + (patReactTimer > 0 ? Math.abs(Math.sin(t * 9.0)) * 0.07 : 0);
  const scaleTarget = 1.0 + (patReactTimer > 0 ? 0.04 : 0);

  const curYaw = stepSpring(spYaw, tgtYaw, dt, 105, 13);
  const curPitch = stepSpring(spPitch, tgtPitch, dt, 105, 13);
  const curRoll = stepSpring(spRoll, tgtRoll, dt, 95, 11);
  const curY = stepSpring(spHoverY, hoverTarget, dt, 90, 12);
  const curScale = stepSpring(spScale, scaleTarget, dt, 120, 14);
  const curFin = stepSpring(spFinSpread, tgtFin, dt, 130, 12);

  if (robotRoot) {
    robotRoot.position.y = curY;
    robotRoot.scale.setScalar(curScale);
  }
  if (headGroup) {
    headGroup.rotation.y = curYaw;
    headGroup.rotation.x = curPitch;
    headGroup.rotation.z = curRoll;
  }
  if (bodyGroup) {
    bodyGroup.rotation.y = curYaw * 0.28;
    bodyGroup.rotation.z = curRoll * 0.25;
  }
  if (finLeft) {
    finLeft.rotation.z = 0.31 + curFin;
    finLeft.position.y = -0.15 + Math.sin(t * 2.4) * 0.015;
  }
  if (finRight) {
    finRight.rotation.z = -0.31 - curFin;
    finRight.position.y = -0.15 + Math.sin(t * 2.4 + 0.6) * 0.015;
  }
  if (hoverRing) {
    hoverRing.rotation.y = t * 0.6;
  }

  const targetColor = new THREE.Color(EMO_COLORS[emo] || '#8be0ff');
  const boost = (emo === 'sleeping' ? 0.55 : 1.35) + audioAmp * 2.2 + (patReactTimer > 0 ? 0.7 : 0);
  for (const m of emissiveMats) {
    m.emissive.lerp(targetColor, 0.12);
    m.color.lerp(targetColor, 0.12);
    m.emissiveIntensity = THREE.MathUtils.lerp(m.emissiveIntensity, boost, 0.14);
  }
  rimIce.color.lerp(targetColor, 0.1);
  floorRingMat.opacity = 0.18 + audioAmp * 0.35;
  floorRing.scale.setScalar(1.0 + audioAmp * 0.14);

  controls.update();
  composer.render();
}
animate();

// ---------------------------------------------------------------------------
// Clean WebSocket Companion Link
// ---------------------------------------------------------------------------
const chatEl = document.getElementById('chat-messages');
const chatInput = document.getElementById('chat-input');
const streamingBanner = document.getElementById('streaming-banner');
const streamingText = document.getElementById('streaming-text');
const btnCancel = document.getElementById('btn-cancel-turn');
const btnPtt = document.getElementById('btn-ptt');
const btnEstop = document.getElementById('btn-estop');
const pulseDot = document.getElementById('core-pulse-dot');
const settingsModal = document.getElementById('settings-modal');
const settingsOutput = document.getElementById('settings-output');

let ws = null;
const cmdHistory = [];
let cmdHistIdx = 0;

function addMessage(role, text, pendingConf = []) {
  const card = document.createElement('div');
  card.className = `msg-card ${role === 'user' ? 'user' : 'assistant'}`;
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
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj));
}

function connectWs() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws/ui`);
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'init') {
      chatEl.innerHTML = '';
      for (const h of msg.history || []) addMessage(h.role, h.text);
      if (msg.vram) document.getElementById('vram-sub').textContent = msg.vram;
    } else if (msg.type === 'frame') {
      Object.assign(liveState, msg.state || {});
      const emo = (liveState.emotion || 'idle').toLowerCase();
      document.getElementById('emotion-badge').textContent = STATE_LABELS[emo] || 'Ready';

      const st = msg.status || {};
      const prov = (st.provider || 'ollama').toLowerCase();
      const tts = (st.tts || 'off').toLowerCase();
      document.getElementById('active-model-pill').textContent = `${prov} · voice ${tts}`;

      btnPtt.classList.toggle('listening', !!msg.mic_listening);
      pulseDot.classList.toggle('listening', !!msg.mic_listening);
      pulseDot.classList.toggle('error', emo === 'error' || !!msg.emergency_stopped);

      if (msg.emergency_stopped) btnEstop.classList.remove('hidden');
      else btnEstop.classList.add('hidden');

      if (msg.streaming_text || liveState.busy) {
        streamingBanner.classList.remove('hidden');
        streamingText.textContent = msg.streaming_text ? `${msg.streaming_text}...` : 'Thinking';
        btnCancel.classList.remove('hidden');
      } else {
        streamingBanner.classList.add('hidden');
        btnCancel.classList.add('hidden');
      }
    } else if (msg.type === 'turn_result') {
      addMessage('assistant', msg.reply, msg.pending_confirmations || []);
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

document.getElementById('btn-reset-cam').addEventListener('click', () => {
  camera.position.set(0.28, 0.28, 3.85);
  controls.target.set(0, 0.16, 0);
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
btnEstop.addEventListener('click', () => sendWs({ type: 'estop', engaged: false }));
document.getElementById('btn-modal-estop').addEventListener('click', () => {
  sendWs({ type: 'estop', engaged: true });
  settingsModal.classList.add('hidden');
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
    camera.position.set(0.28, 0.28, 3.85);
    controls.target.set(0, 0.16, 0);
    controls.update();
  }
});
