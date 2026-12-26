import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

// ---------------------------------------------------------------------------
// Spring-Damper Physics Helper for Organic Companion Motion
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

function smoothstep(edge0, edge1, x) {
  const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
  return t * t * (3 - 2 * t);
}

// ---------------------------------------------------------------------------
// 768x480 Tactile OLED Display Canvas (Midnight Studio Aesthetic)
// ---------------------------------------------------------------------------
const oledCanvas = document.createElement('canvas');
oledCanvas.width = 768;
oledCanvas.height = 480;
const oledCtx = oledCanvas.getContext('2d');
const oledTexture = new THREE.CanvasTexture(oledCanvas);
oledTexture.flipY = true;
oledTexture.colorSpace = THREE.SRGBColorSpace;
oledTexture.anisotropy = 4;

const EMO_COLORS = {
  idle: '#f6c37a',
  happy: '#34d399',
  excited: '#fbbf24',
  listening: '#38bdf8',
  speaking: '#f6c37a',
  thinking: '#60a5fa',
  curious: '#60a5fa',
  concerned: '#f59e0b',
  confused: '#f59e0b',
  error: '#ef4444',
  sad: '#38bdf8',
  angry: '#ef4444',
  sleeping: '#94a3b8',
  task_complete: '#34d399',
  love: '#fb7185',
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
  love: 'Playful',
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

let patReactTimer = 0;
let diagnosticTimer = 0;
let pokeCount = 0;
let pokeResetTimer = 0;
let bounceY = 0;
let bounceVel = 0;
let earSpringZ = 0;
let earVelZ = 0;
let saccadeTimer = 0;
let saccadeX = 0;
let saccadeY = 0;
const eyeOffset = { x: 0, y: 0 };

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
  const ctx = oledCtx;
  const w = oledCanvas.width;
  const h = oledCanvas.height;

  // Deep pure OLED obsidian background
  ctx.fillStyle = '#050609';
  ctx.fillRect(0, 0, w, h);

  let emo = (liveState.emotion || 'idle').toLowerCase();
  if (patReactTimer > 0) {
    emo = pokeCount >= 3 ? 'excited' : (pokeCount === 2 ? 'love' : 'happy');
  }

  // Diagnostic overlay briefly shown on clean tap
  if (diagnosticTimer > 0 && emo !== 'angry' && emo !== 'error') {
    ctx.fillStyle = '#4ADE80';
    ctx.font = 'bold 28px "Consolas", "IBM Plex Mono", monospace';
    ctx.fillText('SYS DIAGNOSTIC // OK', 74, 118);
    ctx.fillStyle = '#E8E6E0';
    ctx.font = 'bold 24px "Consolas", "IBM Plex Mono", monospace';
    ctx.fillText('OLED BUS .... 60.0 HZ', 74, 192);
    ctx.fillText('AI CORE ..... ARMED', 74, 246);
    ctx.fillText('SERVOS ...... NOMINAL', 74, 300);
    ctx.fillStyle = '#C49A62';
    ctx.fillText('STATUS: READY', 74, 372);
    oledTexture.needsUpdate = true;
    return;
  }

  // Live audio bar strip when listening or microphone active
  const micAmp = Math.max(liveState.listening_level || 0, liveState.mic_active ? 0.25 : 0);
  if (micAmp > 0.03) {
    const startX = (w - 494) * 0.5;
    ctx.fillStyle = '#38bdf8';
    for (let i = 0; i < 18; i++) {
      const wave = 0.45 + 0.55 * Math.sin(t * 14 + i * 0.65);
      const barH = Math.max(4, Math.round(Math.min(1, micAmp * 1.4) * wave * 48));
      ctx.fillRect(startX + i * 28, h - 22 - barH, 18, barH);
    }
  }

  const col = EMO_COLORS[emo] || '#f6c37a';
  const targetOx = Math.max(-1, Math.min(1, (liveState.gaze_x || 0) * 0.6 + pointer.x * 0.75 + saccadeX * 0.35));
  const targetOy = Math.max(-1, Math.min(1, -(liveState.gaze_y || 0) * 0.5 + pointer.y * 0.65 + saccadeY * 0.25));
  eyeOffset.x += (targetOx - eyeOffset.x) * 0.14;
  eyeOffset.y += (targetOy - eyeOffset.y) * 0.14;

  const dx = eyeOffset.x * 38;
  const dy = -eyeOffset.y * 26;
  const lx = 262 + dx;
  const rx = 506 + dx;
  const cy = 216 + dy;

  // Periodic natural blink even if backend blink_factor is 0
  const autoBlinkCycle = t % 4.2;
  const isBlinking = (liveState.blink_factor || 0) > 0.55 || (autoBlinkCycle > 0 && autoBlinkCycle < 0.13);

  ctx.save();
  ctx.strokeStyle = col;
  ctx.fillStyle = col;
  ctx.lineWidth = 16;
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.shadowColor = col;
  ctx.shadowBlur = emo === 'sleeping' ? 8 : 16;

  if (isBlinking || emo === 'sleeping') {
    for (const ex of [lx, rx]) {
      ctx.beginPath();
      ctx.arc(ex, cy + 12, 48, Math.PI * 0.12, Math.PI * 0.88);
      ctx.stroke();
    }
    if (emo === 'sleeping') {
      ctx.font = 'bold 42px monospace';
      const drift = Math.sin(t * 2.1) * 10;
      ctx.fillText('z', 595, 145 + drift);
      ctx.font = 'bold 32px monospace';
      ctx.fillText('z', 636, 108 - drift * 0.6);
    }
  } else if (emo === 'happy' || emo === 'task_complete') {
    for (const ex of [lx, rx]) {
      ctx.beginPath();
      ctx.arc(ex, cy + 18, 50, Math.PI * 1.14, Math.PI * 1.86);
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(w / 2 + dx * 0.6, cy + 72, 42, Math.PI * 0.18, Math.PI * 0.82);
    ctx.stroke();
  } else if (emo === 'love') {
    for (const ex of [lx, rx]) {
      const pulse = 1 + Math.sin(t * 6) * 0.08;
      ctx.save();
      ctx.translate(ex, cy + 4);
      ctx.scale(pulse * 1.42, pulse * 1.42);
      ctx.beginPath();
      ctx.moveTo(0, 22);
      ctx.bezierCurveTo(-36, -6, -24, -36, 0, -14);
      ctx.bezierCurveTo(24, -36, 36, -6, 0, 22);
      ctx.fill();
      ctx.restore();
    }
    ctx.beginPath();
    ctx.arc(w / 2 + dx * 0.6, cy + 78, 36, Math.PI * 0.2, Math.PI * 0.8);
    ctx.stroke();
  } else if (emo === 'angry' || emo === 'error') {
    for (const [idx, ex] of [lx, rx].entries()) {
      ctx.beginPath();
      ctx.ellipse(ex, cy + 10, 40, 31, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.lineWidth = 18;
      ctx.beginPath();
      ctx.moveTo(ex - 54, cy - (idx === 0 ? 50 : 20));
      ctx.lineTo(ex + 54, cy - (idx === 0 ? 20 : 50));
      ctx.stroke();
    }
    ctx.lineWidth = 16;
    ctx.beginPath();
    ctx.arc(w / 2 + dx * 0.6, cy + 118, 38, Math.PI * 1.2, Math.PI * 1.8);
    ctx.stroke();
  } else if (emo === 'sad' || emo === 'concerned') {
    for (const [idx, ex] of [lx, rx].entries()) {
      ctx.beginPath();
      ctx.ellipse(ex, cy + 16, 36, 28, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(ex - 46, cy - (idx === 0 ? 20 : 42));
      ctx.lineTo(ex + 46, cy - (idx === 0 ? 42 : 20));
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(w / 2 + dx * 0.6, cy + 124, 34, Math.PI * 1.22, Math.PI * 1.78);
    ctx.stroke();
  } else if (emo === 'excited') {
    for (const ex of [lx, rx]) {
      ctx.beginPath();
      ctx.arc(ex, cy, 54, 0, Math.PI * 2);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(ex, cy, 20, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.beginPath();
    ctx.arc(w / 2 + dx * 0.6, cy + 78, 44, Math.PI * 0.12, Math.PI * 0.88);
    ctx.stroke();
  } else if (emo === 'curious' || emo === 'confused') {
    ctx.beginPath();
    ctx.arc(lx, cy, 48, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.arc(rx, cy - 10, 32, 0, Math.PI * 2);
    ctx.fill();
    if (emo === 'confused') {
      ctx.font = 'bold 52px monospace';
      ctx.fillText('?', 618, 132 + Math.sin(t * 3) * 6);
      ctx.beginPath();
      ctx.moveTo(w / 2 - 34 + dx * 0.5, cy + 96);
      ctx.quadraticCurveTo(w / 2 + dx * 0.5, cy + 82, w / 2 + 34 + dx * 0.5, cy + 98);
      ctx.stroke();
    } else {
      ctx.lineWidth = 10;
      ctx.beginPath();
      ctx.arc(w / 2 + dx * 0.6, cy + 76, 26, Math.PI * 0.24, Math.PI * 0.76);
      ctx.stroke();
    }
  } else {
    // Classic Midnight Studio Companion rounded pill eyes + warm smile (or live speaking mouth)
    for (const ex of [lx, rx]) {
      drawRoundRect(ctx, ex - 34, cy - 46, 68, 92, 32);
      ctx.fill();
    }
    if (emo === 'speaking' || (liveState.speaking_level || 0) > 0.05) {
      const spk = Math.max(0.22, liveState.speaking_level || 0);
      for (let i = 0; i < 7; i++) {
        const dist = Math.abs(i - 3) / 3;
        const wave = 0.52 + 0.48 * Math.sin(t * 16 + i * 0.95);
        const bh = 8 + 34 * spk * (1 - dist * 0.45) * wave;
        drawRoundRect(ctx, w / 2 + dx * 0.5 + (i - 3) * 20 - 5, cy + 78 - bh * 0.5, 10, bh, 5);
        ctx.fill();
      }
    } else if (emo === 'thinking' || liveState.busy) {
      for (let i = 0; i < 3; i++) {
        const wave = 0.5 + 0.5 * Math.sin(t * 6.5 - i * 0.95);
        ctx.beginPath();
        ctx.arc(w / 2 + dx * 0.5 + (i - 1) * 26, cy + 80 - wave * 7, 5 + wave * 3, 0, Math.PI * 2);
        ctx.fill();
      }
    } else {
      ctx.lineWidth = 10;
      ctx.beginPath();
      ctx.arc(w / 2 + dx * 0.6, cy + 74, 26, Math.PI * 0.22, Math.PI * 0.78);
      ctx.stroke();
    }
  }

  ctx.restore();
  oledTexture.needsUpdate = true;
}

// ---------------------------------------------------------------------------
// Midnight Studio WebGL2 Scene (Exact Portfolio Lighting & Pedestal Reticle)
// ---------------------------------------------------------------------------
const canvas = document.getElementById('webgl-canvas');
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.42;

const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 40);
camera.position.set(0.24, 0.52, 4.15);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.target.set(0, -0.08, 0);
controls.minDistance = 2.2;
controls.maxDistance = 6.2;
controls.maxPolarAngle = Math.PI * 0.58;

// Warm Ceramic + Obsidian Studio Three-Point Lighting
const hemi = new THREE.HemisphereLight(0xf8f9fc, 0x1c202b, 0.75);
scene.add(hemi);

const keyLight = new THREE.DirectionalLight(0xfff6e8, 1.45);
keyLight.position.set(3.4, 5.2, 4.5);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(1024, 1024);
keyLight.shadow.camera.near = 0.5;
keyLight.shadow.camera.far = 18;
keyLight.shadow.bias = -0.0005;
keyLight.shadow.normalBias = 0.02;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight(0xc7ddff, 0.65);
fillLight.position.set(-4.0, 2.8, 3.0);
scene.add(fillLight);

const rimWarm = new THREE.DirectionalLight(0xf6c37a, 0.72);
rimWarm.position.set(0.4, 3.2, -4.5);
scene.add(rimWarm);

// Quiet Architectural Polar Reticle Behind Companion (Like Portfolio Stage 03)
const reticleGroup = new THREE.Group();
reticleGroup.position.set(0, 0.08, -0.92);
for (const [r, op, hex] of [
  [1.42, 0.065, 0xf6c37a],
  [1.92, 0.045, 0xffffff],
]) {
  const pts = [];
  for (let i = 0; i <= 96; i++) {
    const a = (i / 96) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * r, Math.sin(a) * r, 0));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicMaterial({ color: hex, transparent: true, opacity: op, depthWrite: false });
  reticleGroup.add(new THREE.Line(geo, mat));
}
scene.add(reticleGroup);

// Very subtle bloom so ONLY the crisp OLED face glows lightly while ceramic stays sharp
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloomPass = new UnrealBloomPass(new THREE.Vector2(800, 600), 0.16, 0.25, 0.90);
composer.addPass(bloomPass);
composer.addPass(new OutputPass());

// Load Rigged Ceramic Companion GLB
let robotRoot = null;
let headGroup = null;
let bodyGroup = null;
const earStates = [];
let pedestalRingMat = null;

const gltfLoader = new GLTFLoader();
gltfLoader.load('/models/korusuke_robot.glb', (gltf) => {
  robotRoot = gltf.scene;
  robotRoot.scale.setScalar(0.92);
  scene.add(robotRoot);

  robotRoot.traverse((obj) => {
    if (obj.name === 'HeadGroup') headGroup = obj;
    if (obj.name === 'BodyGroup') bodyGroup = obj;

    if (obj.isMesh && obj.material) {
      obj.castShadow = true;
      obj.receiveShadow = true;

      if (obj.name.toLowerCase().includes('earpod')) {
        earStates.push({ mesh: obj, baseRotZ: obj.rotation.z });
      }

      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (let i = 0; i < mats.length; i++) {
        const m = mats[i];
        const mName = m.name || '';
        if (obj.name.includes('VisorOLEDScreen') || mName.includes('VisorOLEDCanvas')) {
          obj.material = new THREE.MeshBasicMaterial({
            map: oledTexture,
            transparent: false,
            side: THREE.FrontSide,
            toneMapped: false,
          });
          obj.castShadow = false;
        } else if (mName.includes('Ceramic')) {
          m.color.setHex(0xf0eee8);
          m.roughness = 0.42;
          m.metalness = 0.04;
          m.envMapIntensity = 0.58;
        } else if (mName.includes('BrushedBase')) {
          m.color.setHex(0x23262f);
          m.roughness = 0.34;
          m.metalness = 0.82;
          m.envMapIntensity = 0.85;
        } else if (mName.includes('AmberTrim')) {
          m.color.setHex(0xc49a62);
          m.roughness = 0.28;
          m.metalness = 0.78;
          m.envMapIntensity = 0.90;
          if (obj.name.includes('PedestalInlayRing')) pedestalRingMat = m;
        } else if (mName.includes('PedestalSteel')) {
          m.color.setHex(0x1a1d24);
          m.roughness = 0.52;
          m.metalness = 0.48;
          m.envMapIntensity = 0.65;
        } else if (mName.includes('VisorBezel')) {
          m.color.setHex(0x0d0f13);
          m.roughness = 0.24;
          m.metalness = 0.35;
        } else if (mName.includes('OLEDVisor')) {
          m.color.setHex(0x050609);
          m.roughness = 0.08;
          m.metalness = 0.10;
          m.clearcoat = 0.55;
        }
        m.needsUpdate = true;
      }
    }
  });
});

// Interactive Pointer Tracking + Click-to-Bounce / Diagnostic OLED
const pointer = { x: 0, y: 0 };
let downPos = null;
const raycaster = new THREE.Raycaster();
const ndcPointer = new THREE.Vector2();

canvas.addEventListener('pointermove', (ev) => {
  const rect = canvas.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
  pointer.y = -(((ev.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1);
});

canvas.addEventListener('pointerdown', (ev) => {
  downPos = { x: ev.clientX, y: ev.clientY };
});

canvas.addEventListener('pointerup', (ev) => {
  if (downPos) {
    const dist = Math.hypot(ev.clientX - downPos.x, ev.clientY - downPos.y);
    if (dist < 6) {
      const rect = canvas.getBoundingClientRect();
      ndcPointer.set(
        ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1,
        -(((ev.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1),
      );
      let hit = true;
      if (robotRoot) {
        raycaster.setFromCamera(ndcPointer, camera);
        hit = raycaster.intersectObject(robotRoot, true).length > 0;
      }
      if (hit) {
        pokeCount = (pokeCount % 3) + 1;
        pokeResetTimer = 5.0;
        patReactTimer = 2.0;
        diagnosticTimer = pokeCount === 1 ? 1.65 : 0;
        bounceVel = Math.max(bounceVel, 1.85);
      }
    }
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
const spHeadY = makeSpring(0);
const spScale = makeSpring(0.92);

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, clock.getDelta());
  const t = clock.elapsedTime;

  if (patReactTimer > 0) patReactTimer = Math.max(0, patReactTimer - dt);
  if (diagnosticTimer > 0) diagnosticTimer = Math.max(0, diagnosticTimer - dt);
  if (pokeResetTimer > 0) {
    pokeResetTimer = Math.max(0, pokeResetTimer - dt);
    if (pokeResetTimer === 0) pokeCount = 0;
  }

  saccadeTimer -= dt;
  if (saccadeTimer <= 0) {
    saccadeTimer = 1.8 + Math.random() * 2.5;
    saccadeX = (Math.random() - 0.5) * 0.42;
    saccadeY = (Math.random() - 0.5) * 0.25;
  }

  renderOledFace(t, pointer);

  let emo = (liveState.emotion || 'idle').toLowerCase();
  if (patReactTimer > 0) emo = pokeCount >= 3 ? 'excited' : (pokeCount === 2 ? 'love' : 'happy');
  const audioAmp = Math.max(liveState.listening_level || 0, liveState.speaking_level || 0);

  // Bounce spring dynamics (applied gently to head / root while base stays grounded)
  bounceVel += -28 * bounceY * dt;
  bounceVel *= Math.exp(-6.2 * dt);
  bounceY += bounceVel * dt;

  // Target head orientation
  let tgtYaw = pointer.x * 0.34 + (liveState.gaze_x || 0) * 0.14;
  let tgtPitch = -pointer.y * 0.16 - (liveState.gaze_y || 0) * 0.10;
  let tgtRoll = Math.sin(t * 0.8) * 0.025;
  let headLift = Math.sin(t * 1.45) * 0.012 + Math.max(0, bounceY) * 0.065;

  if (emo === 'curious' || emo === 'confused') {
    tgtRoll = -0.14;
    if (emo === 'confused') tgtYaw -= 0.12;
  } else if (emo === 'thinking') {
    tgtYaw += 0.16 + Math.sin(t * 1.2) * 0.04;
    tgtPitch -= 0.10;
  } else if (emo === 'sleeping') {
    tgtPitch = 0.24 + Math.sin(t * 0.9) * 0.02;
    tgtRoll = Math.sin(t * 0.6) * 0.02;
  } else if (emo === 'listening') {
    tgtPitch -= 0.06;
    headLift += audioAmp * 0.02;
  } else if (emo === 'speaking') {
    tgtPitch += Math.sin(t * 11) * (0.02 + audioAmp * 0.07);
    tgtRoll = Math.sin(t * 4.2) * 0.04;
    headLift += audioAmp * 0.025;
  } else if (emo === 'happy' || emo === 'excited' || emo === 'love' || emo === 'task_complete') {
    tgtRoll = Math.sin(t * 3.8) * 0.08;
    tgtPitch -= 0.04 + Math.abs(Math.sin(t * 4.8)) * 0.05;
  } else if (emo === 'angry' || emo === 'error') {
    tgtPitch -= 0.06;
    tgtRoll = Math.sin(t * 18) * 0.03;
  }

  const curYaw = stepSpring(spYaw, tgtYaw, dt, 100, 12);
  const curPitch = stepSpring(spPitch, tgtPitch, dt, 100, 12);
  const curRoll = stepSpring(spRoll, tgtRoll, dt, 90, 11);
  const curHeadY = stepSpring(spHeadY, headLift, dt, 120, 13);
  const curScale = stepSpring(spScale, 1.0 + Math.max(0, bounceY) * 0.025, dt, 120, 14);

  if (robotRoot) {
    robotRoot.scale.setScalar(curScale);
    robotRoot.position.y = Math.max(0, bounceY) * 0.04;
  }
  if (headGroup) {
    headGroup.rotation.y = curYaw;
    headGroup.rotation.x = curPitch;
    headGroup.rotation.z = curRoll;
    // Neck pivot sits at blender (0, 0, -0.22) -> glTF y = -0.22
    headGroup.position.y = -0.22 + curHeadY;
  }
  if (bodyGroup) {
    bodyGroup.rotation.y = curYaw * 0.16;
  }

  // Floppy spring-driven champagne brass ears (react to tilt & bounce!)
  if (earStates.length > 0) {
    const earAccel = (-curRoll * 0.65 - bounceVel * 0.04 - earSpringZ) * 85 - earVelZ * 10;
    earVelZ += earAccel * dt;
    earSpringZ += earVelZ * dt;
    for (let i = 0; i < earStates.length; i++) {
      const es = earStates[i];
      es.mesh.rotation.z = es.baseRotZ + earSpringZ * (i % 2 === 0 ? 1 : -1);
    }
  }

  if (pedestalRingMat) {
    const targetAccent = new THREE.Color(emo === 'idle' || emo === 'speaking' ? '#c49a62' : (EMO_COLORS[emo] || '#c49a62'));
    pedestalRingMat.color.lerp(targetAccent, 0.08);
  }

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
  camera.position.set(0.24, 0.52, 4.15);
  controls.target.set(0, -0.08, 0);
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
    camera.position.set(0.24, 0.52, 4.15);
    controls.target.set(0, -0.08, 0);
    controls.update();
  }
});
