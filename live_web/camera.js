// Web camera face tracking (MediaPipe Face Landmarker, bundled in vendor/mediapipe/, no network).
// It builds the same packet the iPhone app sends, so index.html and the OBS page treat both alike.
const MP = new URL("./vendor/mediapipe/", import.meta.url).href;
const DEG = 180 / Math.PI;
// Signs that make the avatar a mirror, like the iPhone with the flip boxes unticked. Measured 12-06 by
// rendering the model at known angles and reading the picture back: ParamAngleX +30 gave x +11.9 (wants -),
// ParamAngleZ +20 moved z by -22 (wants +), ParamAngleY +20 (up) moved y by -6 (right as it is). Blendshape
// Left/Right are the person's own sides (screen-left eye shut -> eyeBlinkRight 0.40), as ARKit's.
// Only drawn faces were measured; the page's flip boxes fix a real camera that disagrees.
const SIGN = { yaw: -1, pitch: 1, roll: -1 };

// MediaPipe's transform is a column-major 4x4. Its blendshape names are ARKit's in camelCase.
export function packet(res) {
  const shapes = res.faceBlendshapes?.[0]?.categories;
  const m = res.facialTransformationMatrixes?.[0]?.data;
  if (!shapes || !m) return { FaceFound: false, Rotation: { x: 0, y: 0, z: 0 }, BlendShapes: [] };
  return {
    FaceFound: true,
    Rotation: {
      x: SIGN.yaw * Math.atan2(m[8], m[10]) * DEG,
      y: SIGN.pitch * Math.asin(Math.min(1, Math.max(-1, -m[9]))) * DEG,
      z: SIGN.roll * Math.atan2(m[1], m[5]) * DEG,
    },
    BlendShapes: shapes
      .filter((c) => c.categoryName !== "_neutral")
      .map((c) => ({ k: c.categoryName[0].toUpperCase() + c.categoryName.slice(1), v: c.score })),
  };
}

export async function createLandmarker(mode = "VIDEO") {
  const mp = await import(MP + "vision_bundle.mjs");
  const files = await mp.FilesetResolver.forVisionTasks(MP + "wasm");
  return mp.FaceLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: MP + "face_landmarker.task", delegate: "GPU" },
    runningMode: mode, numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true,
  });
}

// Starts the camera into [video] and calls send(packet) for each new frame. A worker clock drives
// the loop, because a hidden tab stops requestAnimationFrame and slows its timers to once a second.
export async function startCamera(video, deviceId, send) {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { deviceId: deviceId ? { exact: deviceId } : undefined, width: 640, height: 480 }, audio: false,
  });
  video.srcObject = stream;
  await video.play();
  let landmarker;
  try {
    landmarker = await createLandmarker();
  } catch (e) {
    for (const t of stream.getTracks()) t.stop();
    throw e;
  }
  const clock = new Worker(URL.createObjectURL(new Blob(["setInterval(() => postMessage(0), 33)"])));
  let lastTime = -1;
  clock.onmessage = () => {
    if (video.readyState < 2 || video.currentTime === lastTime) return;
    lastTime = video.currentTime;
    send(packet(landmarker.detectForVideo(video, performance.now())));
  };
  return {
    stop() {
      clock.terminate();
      landmarker.close();
      for (const t of stream.getTracks()) t.stop();
      video.srcObject = null;
    },
  };
}
