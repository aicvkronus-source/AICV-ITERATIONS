(() => {
  const CAPTURE_INTERVAL_MS = 125; // ~8 FPS (within 5-10 FPS target)
  const MAX_FRAME_DIM = 640;

  // DOM Elements
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const errorBanner = document.getElementById("errorBanner");
  const errorTitle = document.getElementById("errorTitle");
  const errorMessage = document.getElementById("errorMessage");
  const dismissErrorBtn = document.getElementById("dismissErrorBtn");

  const tabButtons = document.querySelectorAll(".tab-btn");
  const liveTab = document.getElementById("liveTab");
  const uploadTab = document.getElementById("uploadTab");

  // Live Webcam Elements
  const webcamVideo = document.getElementById("webcamVideo");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const captureCanvas = document.getElementById("captureCanvas");
  const cameraPlaceholder = document.getElementById("cameraPlaceholder");
  const liveHudBadge = document.getElementById("liveHudBadge");
  const hudResolution = document.getElementById("hudResolution");

  const toggleCameraBtn = document.getElementById("toggleCameraBtn");
  const snapshotBtn = document.getElementById("snapshotBtn");
  const cameraSelect = document.getElementById("cameraSelect");
  const confidenceSlider = document.getElementById("confidenceSlider");
  const confidenceValue = document.getElementById("confidenceValue");

  const plantCountEl = document.getElementById("plantCount");
  const inferenceTimeEl = document.getElementById("inferenceTime");
  const liveFpsEl = document.getElementById("liveFps");
  const modelInfoEl = document.getElementById("modelInfo");
  const droppedInfoEl = document.getElementById("droppedInfo");
  const liveDetectionList = document.getElementById("liveDetectionList");

  // Upload Elements
  const dropzone = document.getElementById("dropzone");
  const mediaInput = document.getElementById("mediaInput");
  const browseFileBtn = document.getElementById("browseFileBtn");
  const uploadConfidenceSlider = document.getElementById("uploadConfidenceSlider");
  const uploadConfidenceValue = document.getElementById("uploadConfidenceValue");
  const selectedFileName = document.getElementById("selectedFileName");
  const runUploadDetectBtn = document.getElementById("runUploadDetectBtn");
  const uploadSpinner = document.getElementById("uploadSpinner");
  const uploadProgressText = document.getElementById("uploadProgressText");

  const uploadEmptyState = document.getElementById("uploadEmptyState");
  const imageResultView = document.getElementById("imageResultView");
  const annotatedImagePreview = document.getElementById("annotatedImagePreview");
  const downloadImageLink = document.getElementById("downloadImageLink");
  const imgDetCount = document.getElementById("imgDetCount");
  const imgInfTime = document.getElementById("imgInfTime");
  const imgDimensions = document.getElementById("imgDimensions");
  const imageDetectionList = document.getElementById("imageDetectionList");

  const videoResultView = document.getElementById("videoResultView");
  const annotatedVideoPlayer = document.getElementById("annotatedVideoPlayer");
  const downloadVideoLink = document.getElementById("downloadVideoLink");
  const videoFramePlayer = document.getElementById("videoFramePlayer");
  const videoFramePreviewImg = document.getElementById("videoFramePreviewImg");
  const playFramesBtn = document.getElementById("playFramesBtn");
  const frameScrubberSlider = document.getElementById("frameScrubberSlider");
  const frameScrubberLabel = document.getElementById("frameScrubberLabel");
  const vidMaxCount = document.getElementById("vidMaxCount");
  const vidAvgInf = document.getElementById("vidAvgInf");
  const vidTotalFrames = document.getElementById("vidTotalFrames");
  const vidAvgCount = document.getElementById("vidAvgCount");

  // State
  let mediaStream = null;
  let isCameraRunning = false;
  let captureTimer = null;
  let isEncodingFrame = false;
  let ws = null;
  let reconnectTimer = null;
  let reconnectDelayMs = 1000;
  let healthPollTimer = null;
  let backendHealthy = false;
  let currentConf = 0.4;
  let latestDetections = [];
  let latestFrameDims = { width: 640, height: 480 };
  let totalDroppedFrames = 0;
  let responseTimestamps = [];
  let lastDetectionAt = 0;

  let selectedUploadFile = null;
  let previewFramesData = [];
  let framePlaybackTimer = null;
  let currentPreviewIndex = 0;

  // Backend origin helper (supports same-origin FastAPI serving AND file:// / Live Server fallback)
  let apiBaseUrl = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

  function apiUrl(path) {
    return `${apiBaseUrl}${path}`;
  }

  // --- Helpers ---
  function showError(title, message) {
    errorTitle.textContent = title;
    errorMessage.textContent = message;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.classList.add("hidden");
  }

  dismissErrorBtn.addEventListener("click", clearError);

  function setStatus(state, text) {
    statusDot.classList.remove("connected", "disconnected");
    if (state === "connected") {
      statusDot.classList.add("connected");
    } else if (state === "disconnected") {
      statusDot.classList.add("disconnected");
    }
    statusText.textContent = text;
  }

  function syncConfidence(value) {
    const num = Math.max(0.1, Math.min(0.9, Number(value) || 0.4));
    currentConf = num;
    const formatted = num.toFixed(2);
    confidenceSlider.value = formatted;
    uploadConfidenceSlider.value = formatted;
    confidenceValue.textContent = formatted;
    uploadConfidenceValue.textContent = formatted;

    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "config", conf: currentConf }));
    }
  }

  confidenceSlider.addEventListener("input", (e) => syncConfidence(e.target.value));
  uploadConfidenceSlider.addEventListener("input", (e) => syncConfidence(e.target.value));

  // --- Tab Switching ---
  tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      tabButtons.forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      liveTab.classList.toggle("active", target === "live");
      uploadTab.classList.toggle("active", target === "upload");
      if (target === "live" && isCameraRunning) {
        resizeOverlayCanvas();
        drawOverlay();
      }
    });
  });

  // --- Backend Health & WebSocket ---
  async function checkHealth() {
    const candidates = window.location.protocol === "file:" ? ["http://127.0.0.1:8000"] : [apiBaseUrl, "http://127.0.0.1:8000"];
    for (const base of [...new Set(candidates)]) {
      try {
        const res = await fetch(`${base}/health`, { cache: "no-store" });
        if (!res.ok) continue;
        const contentType = res.headers.get("content-type") || "";
        if (!contentType.includes("application/json")) continue;
        const data = await res.json();
        apiBaseUrl = base;
        backendHealthy = Boolean(data.model_loaded);
        const deviceLabel = (data.device || "cpu").toUpperCase();
        modelInfoEl.textContent = `${deviceLabel} · ${data.imgsz || 640}px`;

        if (!ws || ws.readyState !== WebSocket.OPEN) {
          setStatus("connected", `Backend Ready (${deviceLabel})`);
        }
        return true;
      } catch {
        // Try next candidate
      }
    }
    backendHealthy = false;
    setStatus("disconnected", "Backend Disconnected");
    return false;
  }

  function buildWsUrl() {
    if (apiBaseUrl) {
      const wsBase = apiBaseUrl.replace(/^http/, "ws");
      return `${wsBase}/ws/detect?conf=${encodeURIComponent(currentConf)}`;
    }
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/ws/detect?conf=${encodeURIComponent(currentConf)}`;
  }

  function connectWebSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    if (reconnectTimer) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }

    setStatus("connecting", "Connecting WebSocket...");
    const socket = new WebSocket(buildWsUrl());
    socket.binaryType = "arraybuffer";
    ws = socket;

    socket.onopen = () => {
      if (ws !== socket) return;
      reconnectDelayMs = 1000;
      setStatus("connected", "Live WS Connected");
      if (errorTitle.textContent === "Backend Disconnected") {
        clearError();
      }
      socket.send(JSON.stringify({ type: "config", conf: currentConf }));
    };

    socket.onmessage = (event) => {
      if (ws !== socket) return;
      let payload;
      try {
        payload = JSON.parse(event.data);
      } catch {
        return;
      }

      if (payload.error) {
        showError("Inference Error", payload.error);
        return;
      }

      const detections = Array.isArray(payload.detections) ? payload.detections : [];
      latestDetections = detections;
      latestFrameDims = {
        width: payload.image_width || latestFrameDims.width,
        height: payload.image_height || latestFrameDims.height,
      };
      lastDetectionAt = performance.now();

      if (typeof payload.dropped_frames === "number" && payload.dropped_frames > 0) {
        totalDroppedFrames += payload.dropped_frames;
        droppedInfoEl.textContent = `${totalDroppedFrames} dropped`;
      }

      updateLiveTelemetry(detections, payload.inference_ms);
      drawOverlay();
    };

    socket.onerror = () => {
      if (ws !== socket) return;
      setStatus("disconnected", "Backend Disconnected");
    };

    socket.onclose = () => {
      if (ws !== socket) return;
      ws = null;
      setStatus("disconnected", `Reconnecting in ${Math.round(reconnectDelayMs / 1000)}s...`);
      if (isCameraRunning) {
        showError(
          "Backend Disconnected",
          "Lost connection to detection server. Retrying automatically..."
        );
      }
      scheduleReconnect();
    };
  }

  function scheduleReconnect() {
    if (reconnectTimer) return;
    const delay = reconnectDelayMs;
    reconnectDelayMs = Math.min(8000, reconnectDelayMs * 2);
    reconnectTimer = setTimeout(async () => {
      reconnectTimer = null;
      const healthy = await checkHealth();
      if (healthy || isCameraRunning) {
        connectWebSocket();
      } else {
        scheduleReconnect();
      }
    }, delay);
  }

  // --- Camera Enumeration & Controls ---
  async function populateCameraList() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cameras = devices.filter((d) => d.kind === "videoinput");
      const previousVal = cameraSelect.value;
      cameraSelect.innerHTML = "";

      if (cameras.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No camera found";
        cameraSelect.appendChild(opt);
        return;
      }

      cameras.forEach((cam, idx) => {
        const opt = document.createElement("option");
        opt.value = cam.deviceId;
        opt.textContent = cam.label || `Camera ${idx + 1}`;
        cameraSelect.appendChild(opt);
      });

      if (previousVal && cameras.some((c) => c.deviceId === previousVal)) {
        cameraSelect.value = previousVal;
      }
    } catch {
      // Ignore device enumeration failures before permission is granted.
    }
  }

  async function startCamera() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError(
        "Camera Unsupported",
        "Your browser does not support webcam capture (getUserMedia). Use Image / Video Upload instead."
      );
      return;
    }

    clearError();
    const selectedDeviceId = cameraSelect.value;
    const constraints = {
      audio: false,
      video: selectedDeviceId
        ? { deviceId: { exact: selectedDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "environment" },
    };

    try {
      stopCameraStreamOnly();
      mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
      webcamVideo.srcObject = mediaStream;
      await webcamVideo.play();

      isCameraRunning = true;
      totalDroppedFrames = 0;
      responseTimestamps = [];
      droppedInfoEl.textContent = "0 dropped";

      cameraPlaceholder.classList.add("hidden");
      liveHudBadge.classList.remove("hidden");
      toggleCameraBtn.textContent = "Stop Camera";
      toggleCameraBtn.classList.remove("btn-primary");
      toggleCameraBtn.classList.add("btn-danger");
      snapshotBtn.disabled = false;

      await populateCameraList();
      const activeTrack = mediaStream.getVideoTracks()[0];
      if (activeTrack && activeTrack.getSettings().deviceId) {
        cameraSelect.value = activeTrack.getSettings().deviceId;
      }

      resizeOverlayCanvas();
      connectWebSocket();
      startCaptureLoop();
    } catch (err) {
      stopCamera();
      if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
        showError(
          "Camera Permission Denied",
          "Please allow webcam access in your browser address bar and click Start Camera again."
        );
      } else if (err && err.name === "NotFoundError") {
        showError(
          "No Camera Detected",
          "No webcam device was found. Connect a camera or use the Image / Video Upload tab."
        );
      } else {
        showError("Camera Error", err?.message || "Unable to access webcam.");
      }
    }
  }

  function stopCameraStreamOnly() {
    if (captureTimer) {
      clearInterval(captureTimer);
      captureTimer = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    webcamVideo.srcObject = null;
  }

  function stopCamera() {
    stopCameraStreamOnly();
    isCameraRunning = false;
    latestDetections = [];
    responseTimestamps = [];
    isEncodingFrame = false;

    clearOverlay();
    cameraPlaceholder.classList.remove("hidden");
    liveHudBadge.classList.add("hidden");
    toggleCameraBtn.textContent = "Start Camera";
    toggleCameraBtn.classList.remove("btn-danger");
    toggleCameraBtn.classList.add("btn-primary");
    snapshotBtn.disabled = true;

    plantCountEl.textContent = "0";
    inferenceTimeEl.textContent = "-- ms";
    liveFpsEl.textContent = "0.0";
    renderDetectionList(liveDetectionList, [], "Camera stopped.");
  }

  toggleCameraBtn.addEventListener("click", () => {
    if (isCameraRunning) {
      stopCamera();
    } else {
      startCamera();
    }
  });

  cameraSelect.addEventListener("change", () => {
    if (isCameraRunning) {
      startCamera();
    }
  });

  // --- Capture & Inference Loop ---
  function startCaptureLoop() {
    if (captureTimer) clearInterval(captureTimer);
    captureTimer = setInterval(captureAndSendFrame, CAPTURE_INTERVAL_MS);
  }

  function captureAndSendFrame() {
    if (!isCameraRunning || isEncodingFrame) return;
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (ws.bufferedAmount > 0) return;

    const vw = webcamVideo.videoWidth;
    const vh = webcamVideo.videoHeight;
    if (!vw || !vh) return;

    // Clear stale boxes if no server reply for >1.5s
    if (lastDetectionAt && performance.now() - lastDetectionAt > 1500 && latestDetections.length > 0) {
      latestDetections = [];
      clearOverlay();
    }

    const scale = Math.min(1, MAX_FRAME_DIM / Math.max(vw, vh));
    const targetW = Math.max(1, Math.round(vw * scale));
    const targetH = Math.max(1, Math.round(vh * scale));

    if (captureCanvas.width !== targetW || captureCanvas.height !== targetH) {
      captureCanvas.width = targetW;
      captureCanvas.height = targetH;
    }
    hudResolution.textContent = `${targetW}×${targetH}`;

    const ctx = captureCanvas.getContext("2d");
    ctx.drawImage(webcamVideo, 0, 0, targetW, targetH);

    isEncodingFrame = true;
    captureCanvas.toBlob(
      (blob) => {
        isEncodingFrame = false;
        if (!blob || !isCameraRunning || !ws || ws.readyState !== WebSocket.OPEN) return;
        blob.arrayBuffer().then((buffer) => {
          if (ws && ws.readyState === WebSocket.OPEN && ws.bufferedAmount === 0) {
            ws.send(buffer);
          }
        });
      },
      "image/jpeg",
      0.8
    );
  }

  // --- Overlay Drawing & Alignment ---
  function getVideoRenderBox() {
    const rect = webcamVideo.getBoundingClientRect();
    const vw = webcamVideo.videoWidth || latestFrameDims.width;
    const vh = webcamVideo.videoHeight || latestFrameDims.height;
    if (!rect.width || !rect.height || !vw || !vh) {
      return { width: rect.width, height: rect.height, renderW: rect.width, renderH: rect.height, offsetX: 0, offsetY: 0 };
    }
    const scale = Math.min(rect.width / vw, rect.height / vh);
    const renderW = vw * scale;
    const renderH = vh * scale;
    const offsetX = (rect.width - renderW) / 2;
    const offsetY = (rect.height - renderH) / 2;
    return { width: rect.width, height: rect.height, renderW, renderH, offsetX, offsetY };
  }

  function resizeOverlayCanvas() {
    const rect = overlayCanvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = window.devicePixelRatio || 1;
    overlayCanvas.width = Math.round(rect.width * dpr);
    overlayCanvas.height = Math.round(rect.height * dpr);
    const ctx = overlayCanvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function clearOverlay() {
    const ctx = overlayCanvas.getContext("2d");
    const rect = overlayCanvas.getBoundingClientRect();
    ctx.clearRect(0, 0, rect.width || overlayCanvas.width, rect.height || overlayCanvas.height);
  }

  function drawBoxesOnContext(ctx, detections, frameW, frameH, offsetX, offsetY, renderW, renderH) {
    const scaleX = renderW / frameW;
    const scaleY = renderH / frameH;

    ctx.lineWidth = 2.5;
    ctx.font = "600 13px Inter, -apple-system, sans-serif";
    ctx.textBaseline = "middle";

    detections.forEach((det) => {
      const [bx1, by1, bx2, by2] = det.bbox;
      const [bcx, bcy] = Array.isArray(det.center) && det.center.length === 2
        ? det.center
        : [(bx1 + bx2) / 2, (by1 + by2) / 2];
      const x1 = offsetX + bx1 * scaleX;
      const y1 = offsetY + by1 * scaleY;
      const w = (bx2 - bx1) * scaleX;
      const h = (by2 - by1) * scaleY;
      const cx = offsetX + bcx * scaleX;
      const cy = offsetY + bcy * scaleY;

      // Bounding box
      ctx.strokeStyle = "#34d399";
      ctx.fillStyle = "rgba(52, 211, 153, 0.12)";
      ctx.beginPath();
      ctx.rect(x1, y1, w, h);
      ctx.fill();
      ctx.stroke();

      // Center crosshair + dot + (x, y) badge
      const cross = 7;
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - cross, cy);
      ctx.lineTo(cx + cross, cy);
      ctx.moveTo(cx, cy - cross);
      ctx.lineTo(cx, cy + cross);
      ctx.stroke();

      ctx.fillStyle = "#fbbf24";
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.fill();

      const centerCaption = `(${Math.round(bcx)}, ${Math.round(bcy)})`;
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
      const cw = ctx.measureText(centerCaption).width + 10;
      const ch = 18;
      const cPillX = Math.min(offsetX + renderW - cw, cx + 10);
      const cPillY = Math.max(offsetY, Math.min(offsetY + renderH - ch, cy - ch / 2));
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.fillRect(cPillX, cPillY, cw, ch);
      ctx.fillStyle = "#fbbf24";
      ctx.fillText(centerCaption, cPillX + 5, cPillY + ch / 2);

      // Label pill
      ctx.lineWidth = 2.5;
      ctx.font = "600 13px Inter, -apple-system, sans-serif";
      const caption = `${det.label} ${(det.confidence * 100).toFixed(1)}%`;
      const textWidth = ctx.measureText(caption).width;
      const pillW = textWidth + 14;
      const pillH = 22;
      const pillX = Math.max(offsetX, Math.min(offsetX + renderW - pillW, x1));
      const pillY = y1 - pillH >= offsetY ? y1 - pillH : y1;

      ctx.fillStyle = "#065f46";
      ctx.fillRect(pillX, pillY, pillW, pillH);
      ctx.fillStyle = "#ecfdf5";
      ctx.fillText(caption, pillX + 7, pillY + pillH / 2);
    });
  }

  function drawOverlay() {
    resizeOverlayCanvas();
    clearOverlay();
    if (!isCameraRunning || latestDetections.length === 0) return;

    const ctx = overlayCanvas.getContext("2d");
    const box = getVideoRenderBox();
    drawBoxesOnContext(
      ctx,
      latestDetections,
      latestFrameDims.width,
      latestFrameDims.height,
      box.offsetX,
      box.offsetY,
      box.renderW,
      box.renderH
    );
  }

  window.addEventListener("resize", () => {
    if (isCameraRunning) drawOverlay();
  });

  // --- Telemetry & Detection List ---
  function updateLiveTelemetry(detections, inferenceMs) {
    const now = performance.now();
    responseTimestamps.push(now);
    responseTimestamps = responseTimestamps.filter((t) => now - t <= 2000);
    const fps = responseTimestamps.length > 1
      ? ((responseTimestamps.length - 1) * 1000) / (now - responseTimestamps[0])
      : responseTimestamps.length;

    plantCountEl.textContent = String(detections.length);
    inferenceTimeEl.textContent =
      typeof inferenceMs === "number" ? `${inferenceMs.toFixed(1)} ms` : "-- ms";
    liveFpsEl.textContent = fps.toFixed(1);

    renderDetectionList(liveDetectionList, detections, "No corn plants above threshold.");
  }

  function renderDetectionList(listEl, detections, emptyMsg) {
    listEl.innerHTML = "";
    if (!detections || detections.length === 0) {
      const li = document.createElement("li");
      li.className = "empty-item";
      li.textContent = emptyMsg;
      listEl.appendChild(li);
      return;
    }

    detections.forEach((det, idx) => {
      const li = document.createElement("li");
      li.className = "detection-item";

      const labelSpan = document.createElement("span");
      labelSpan.className = "detection-label";
      labelSpan.textContent = `#${idx + 1} ${det.label}`;

      const metaSpan = document.createElement("span");
      metaSpan.className = "detection-meta";
      const [x1, y1, x2, y2] = det.bbox.map((v) => Math.round(v));
      const [cx, cy] = Array.isArray(det.center) && det.center.length === 2
        ? det.center.map((v) => Math.round(v))
        : [Math.round((x1 + x2) / 2), Math.round((y1 + y2) / 2)];
      metaSpan.textContent = `${(det.confidence * 100).toFixed(1)}% · Center: (${cx}, ${cy}) · Box: [${x1}, ${y1}, ${x2}, ${y2}]`;

      li.appendChild(labelSpan);
      li.appendChild(metaSpan);
      listEl.appendChild(li);
    });
  }

  // --- Snapshot ---
  snapshotBtn.addEventListener("click", () => {
    if (!isCameraRunning || !webcamVideo.videoWidth) return;
    const vw = webcamVideo.videoWidth;
    const vh = webcamVideo.videoHeight;

    const snapCanvas = document.createElement("canvas");
    snapCanvas.width = vw;
    snapCanvas.height = vh;
    const ctx = snapCanvas.getContext("2d");
    ctx.drawImage(webcamVideo, 0, 0, vw, vh);

    if (latestDetections.length > 0) {
      drawBoxesOnContext(
        ctx,
        latestDetections,
        latestFrameDims.width,
        latestFrameDims.height,
        0,
        0,
        vw,
        vh
      );
    }

    const link = document.createElement("a");
    const stamp = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
    link.download = `corn-snapshot-${stamp}.png`;
    link.href = snapCanvas.toDataURL("image/png");
    link.click();
  });

  // --- Image / Video Upload ---
  function setSelectedFile(file) {
    if (!file) return;
    selectedUploadFile = file;
    selectedFileName.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
    runUploadDetectBtn.disabled = false;
  }

  browseFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    mediaInput.click();
  });

  dropzone.addEventListener("click", () => mediaInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      mediaInput.click();
    }
  });

  mediaInput.addEventListener("change", (e) => {
    if (e.target.files && e.target.files[0]) {
      setSelectedFile(e.target.files[0]);
      // Reset so re-selecting the same file still fires change.
      mediaInput.value = "";
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) setSelectedFile(file);
  });

  function stopFramePlayback() {
    if (framePlaybackTimer) {
      clearInterval(framePlaybackTimer);
      framePlaybackTimer = null;
    }
    playFramesBtn.textContent = "Play";
  }

  function showPreviewFrame(idx) {
    if (!previewFramesData.length) return;
    currentPreviewIndex = Math.max(0, Math.min(previewFramesData.length - 1, idx));
    const item = previewFramesData[currentPreviewIndex];
    videoFramePreviewImg.src = item.image;
    frameScrubberSlider.value = String(currentPreviewIndex);
    frameScrubberLabel.textContent = `Frame ${item.frame} (${item.timestamp_sec}s) · ${item.count} corn`;
  }

  frameScrubberSlider.addEventListener("input", (e) => {
    stopFramePlayback();
    showPreviewFrame(Number(e.target.value));
  });

  playFramesBtn.addEventListener("click", () => {
    if (framePlaybackTimer) {
      stopFramePlayback();
      return;
    }
    if (!previewFramesData.length) return;
    playFramesBtn.textContent = "Pause";
    framePlaybackTimer = setInterval(() => {
      const next = (currentPreviewIndex + 1) % previewFramesData.length;
      showPreviewFrame(next);
    }, 220);
  });

  function isVideoFile(file) {
    if (file.type && file.type.startsWith("video/")) return true;
    return /\.(mp4|webm|mov|avi|mkv|m4v|mpeg|mpg)$/i.test(file.name || "");
  }

  runUploadDetectBtn.addEventListener("click", async () => {
    if (!selectedUploadFile) return;

    clearError();
    stopFramePlayback();
    const isVideo = isVideoFile(selectedUploadFile);
    const endpoint = apiUrl(
      isVideo
        ? `/detect-video?conf=${encodeURIComponent(currentConf)}`
        : `/detect-image?conf=${encodeURIComponent(currentConf)}`
    );

    const formData = new FormData();
    formData.append("file", selectedUploadFile);

    uploadSpinner.classList.remove("hidden");
    uploadProgressText.textContent = isVideo
      ? "Processing video frames with YOLO..."
      : "Running YOLO image inference...";
    runUploadDetectBtn.disabled = true;

    try {
      const res = await fetch(endpoint, { method: "POST", body: formData });
      const rawText = await res.text();
      let data;
      try {
        data = JSON.parse(rawText);
      } catch {
        throw new Error(rawText || `Server returned HTTP ${res.status}`);
      }
      if (!res.ok) {
        throw new Error(data.detail || `Server returned ${res.status}`);
      }

      uploadEmptyState.classList.add("hidden");

      if (!isVideo) {
        videoResultView.classList.add("hidden");
        imageResultView.classList.remove("hidden");

        annotatedImagePreview.src = data.annotated_image;
        downloadImageLink.href = data.annotated_image;
        imgDetCount.textContent = String(data.count ?? 0);
        imgInfTime.textContent = `${Number(data.inference_ms || 0).toFixed(1)} ms`;
        imgDimensions.textContent = `${data.image_width}×${data.image_height}`;
        renderDetectionList(
          imageDetectionList,
          data.detections || [],
          "No corn plants detected at this confidence threshold."
        );
      } else {
        imageResultView.classList.add("hidden");
        videoResultView.classList.remove("hidden");

        vidMaxCount.textContent = String(data.max_detections ?? 0);
        vidAvgInf.textContent = `${Number(data.avg_inference_ms || 0).toFixed(1)} ms`;
        vidTotalFrames.textContent = String(data.total_frames ?? 0);
        vidAvgCount.textContent = Number(data.avg_detections || 0).toFixed(1);

        const resolvedVideoUrl = apiUrl(data.video_url);
        downloadVideoLink.href = resolvedVideoUrl;
        previewFramesData = data.preview_frames || [];

        // Show annotated frame scrubber immediately if available, and swap to native <video> only if playable.
        annotatedVideoPlayer.classList.add("hidden");
        annotatedVideoPlayer.removeAttribute("src");
        if (previewFramesData.length > 0) {
          videoFramePlayer.classList.remove("hidden");
          frameScrubberSlider.max = String(previewFramesData.length - 1);
          showPreviewFrame(0);
        } else {
          videoFramePlayer.classList.add("hidden");
        }

        annotatedVideoPlayer.onloadeddata = () => {
          if (annotatedVideoPlayer.videoWidth > 0 && annotatedVideoPlayer.videoHeight > 0) {
            annotatedVideoPlayer.classList.remove("hidden");
            videoFramePlayer.classList.add("hidden");
          }
        };
        annotatedVideoPlayer.onerror = () => {
          annotatedVideoPlayer.classList.add("hidden");
          if (previewFramesData.length > 0) {
            videoFramePlayer.classList.remove("hidden");
          }
        };
        annotatedVideoPlayer.src = resolvedVideoUrl;
      }
    } catch (err) {
      showError("Upload Detection Failed", err?.message || "Could not process uploaded media.");
    } finally {
      uploadSpinner.classList.add("hidden");
      runUploadDetectBtn.disabled = false;
    }
  });

  // --- Initialization ---
  async function init() {
    syncConfidence(0.4);
    await populateCameraList();
    const healthy = await checkHealth();
    if (healthy) {
      connectWebSocket();
    } else {
      scheduleReconnect();
    }
    healthPollTimer = setInterval(checkHealth, 10000);
  }

  window.addEventListener("beforeunload", () => {
    if (healthPollTimer) clearInterval(healthPollTimer);
    stopCamera();
    if (ws) ws.close();
  });

  init();
})();
