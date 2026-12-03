// Camera view and capture. Captured photos are sent to the local backend,
// which saves them to backend/data/raw/ and runs Hand Landmarker on them.

import { createFeedback } from "./feedback/feedback.js";
import { analyzeFrame, saveCapture } from "./api.js";
import { statusLines } from "./result.js";
import { HAND_CONNECTIONS, addPhoto, isViewerOpen, loadThumbnail } from "./thumbnail.js";

// Saved photos match what the camera sees; only the on-screen preview is mirrored.
const MIRROR_SAVED = false;

const stage = document.getElementById("stage");
const video = document.getElementById("video");
const canvas = document.getElementById("canvas");
const flash = document.getElementById("flash");
const statusText = document.getElementById("status");
const shutter = document.getElementById("shutter");

const feedback = createFeedback(document.getElementById("feedback"));

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia) {
    showStatus("This browser does not support camera access.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
      audio: false,
    });
    video.srcObject = stream;
    await video.play();
    shutter.disabled = false;
  } catch (err) {
    showStatus(
      err.name === "NotAllowedError"
        ? "Camera access was blocked. Allow it in your browser settings and reload."
        : `Could not start the camera: ${err.message}`
    );
  }
}

// Match the stage to the camera's shape so the preview has no black bars
video.addEventListener("resize", () => {
  if (video.videoWidth) stage.style.setProperty("--ar", `${video.videoWidth} / ${video.videoHeight}`);
});

function showStatus(message) {
  statusText.textContent = message;
  statusText.hidden = false;
}

async function capture() {
  if (!video.videoWidth) return;

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext("2d");
  ctx.save();
  if (MIRROR_SAVED) {
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);
  }
  ctx.drawImage(video, 0, 0);
  ctx.restore();
  flashScreen();

  const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
  try {
    const { name, annotation } = await saveCapture(blob);
    // Opens the new photo, with its letter and corrections on top
    addPhoto(name, annotation, { open: true });
  } catch (err) {
    console.error(err);
    feedback.text.setLines(["Could not save the photo. Is backend/server.py running?"]);
  }
}

function flashScreen() {
  flash.classList.add("on");
  requestAnimationFrame(() => requestAnimationFrame(() => flash.classList.remove("on")));
}

// ---------------------------------------------------------------------------
// Live mode: send a frame, show the result, then send the next frame.
// Only one frame is in flight at a time, so a slow backend just lowers the
// frame rate instead of piling up requests. Nothing is saved; the shutter
// still saves a photo.
// ---------------------------------------------------------------------------
const overlay = document.getElementById("overlay");
const liveToggle = document.getElementById("live-toggle");
const liveCanvas = document.createElement("canvas");
const LIVE_PAUSE_MS = 100; // breathing room between frames
const HISTORY = 3; // frames used to steady the letter

let live = true;
let loopId = 0; // a new id each time live starts, so an old loop stops itself
let recentLetters = []; // accepted letters (or null) of the last frames

function setLive(on) {
  live = on;
  liveToggle.setAttribute("aria-pressed", String(on));
  liveToggle.textContent = on ? "Live" : "Live off";
  recentLetters = [];
  loopId += 1;
  if (!on) clearOverlay();
  else liveStep(loopId);
}

async function liveStep(id) {
  if (!live || id !== loopId) return;
  if (!video.videoWidth || isViewerOpen()) {
    setTimeout(() => liveStep(id), 300);
    return;
  }
  liveCanvas.width = video.videoWidth;
  liveCanvas.height = video.videoHeight;
  liveCanvas.getContext("2d").drawImage(video, 0, 0);
  // JPEG is much smaller than PNG, so each frame uploads faster
  const blob = await new Promise((resolve) => liveCanvas.toBlob(resolve, "image/jpeg", 0.9));
  try {
    const result = await analyzeFrame(blob);
    if (live && id === loopId) showLive(result);
  } catch (err) {
    console.error(err);
    feedback.text.setLines(["Live check failed. Is backend/server.py running?"]);
  }
  setTimeout(() => liveStep(id), LIVE_PAUSE_MS);
}

function showLive({ annotation, errors, feedback: result }) {
  drawOverlay(annotation);

  recentLetters.push(annotation.status === "ok" ? annotation.predicted_letter : null);
  recentLetters = recentLetters.slice(-HISTORY);
  // Show a letter only when most recent frames agree, so it doesn't flicker
  const counts = {};
  for (const l of recentLetters) if (l) counts[l] = (counts[l] ?? 0) + 1;
  const steady = Object.keys(counts).find((l) => counts[l] * 2 > HISTORY);

  if (steady) {
    const lines = [`Letter: ${steady}`];
    // Corrections only when this frame is the steady letter, so they match it
    if (annotation.status === "ok" && annotation.predicted_letter === steady && result) {
      lines.push(...result.lines);
      if (errors) console.debug("Signage errors", steady, errors);
    }
    feedback.text.setLines(lines);
  } else if (annotation.status !== "ok") {
    feedback.text.setLines(statusLines(annotation));
  }
}

function drawOverlay(annotation) {
  overlay.width = annotation.width;
  overlay.height = annotation.height;
  const ctx = overlay.getContext("2d");
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  const lineWidth = Math.max(2, overlay.width / 400);
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";
  for (const hand of annotation.hands) {
    const points = hand.normalized_landmarks.map((p) => [p.x * overlay.width, p.y * overlay.height]);
    ctx.strokeStyle = annotation.status === "ok" ? "#4ade80" : "#facc15";
    ctx.beginPath();
    for (const [a, b] of HAND_CONNECTIONS) {
      ctx.moveTo(...points[a]);
      ctx.lineTo(...points[b]);
    }
    ctx.stroke();
    ctx.fillStyle = "#f87171";
    for (const [x, y] of points) {
      ctx.beginPath();
      ctx.arc(x, y, lineWidth * 1.8, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function clearOverlay() {
  overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
}

liveToggle.addEventListener("click", () => setLive(!live));

feedback.text.setLines(["Show your hand to the camera"]);

shutter.addEventListener("click", capture);

document.addEventListener("keydown", (e) => {
  if (isViewerOpen()) return;
  if (e.code === "Space" && !shutter.disabled) {
    e.preventDefault();
    capture();
  }
});

startCamera();
loadThumbnail();
setLive(true);
