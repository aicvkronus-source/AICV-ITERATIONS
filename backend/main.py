from __future__ import annotations

import asyncio
import base64
import json
import os
import tempfile
import time
import uuid
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Ensure Ultralytics writes settings to a writable directory when AppData is restricted.
if "YOLO_CONFIG_DIR" not in os.environ:
    os.environ["YOLO_CONFIG_DIR"] = tempfile.gettempdir()

from ultralytics import YOLO  # noqa: E402

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent
MODEL_PATH = PROJECT_ROOT / "best.pt"
FRONTEND_DIR = PROJECT_ROOT / "frontend"
VIDEO_OUTPUT_DIR = Path(tempfile.gettempdir()) / "corn_detector_videos"
VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_CONF = 0.4
INFERENCE_IMGSZ = 640
MAX_VIDEO_PREVIEW_FRAMES = 45


class ModelState:
    """Holds the loaded YOLO model, target device, and class label mapping."""

    def __init__(self) -> None:
        self.model: YOLO | None = None
        self.device: str = "cpu"
        self.names: dict[int, str] = {}
        self.resolved_weights: Path | None = None


state = ModelState()


def _resolve_weights_path(model_path: Path) -> Path:
    """Return a loadable .pt file path, packing extracted PyTorch checkpoint directories if needed."""
    if not model_path.exists():
        raise FileNotFoundError(f"YOLO weights not found at: {model_path}")

    if model_path.is_file():
        return model_path

    # Handle case where best.pt was extracted into a directory (e.g., best.pt/best/data.pkl).
    cached_pt = Path(tempfile.gettempdir()) / "corn_detector_packed_best.pt"
    latest_mtime = max((p.stat().st_mtime for p in model_path.rglob("*") if p.is_file()), default=0.0)
    if cached_pt.exists() and cached_pt.stat().st_mtime >= latest_mtime:
        return cached_pt

    with zipfile.ZipFile(cached_pt, "w", compression=zipfile.ZIP_STORED) as zf:
        for file_path in sorted(model_path.rglob("*")):
            if file_path.is_file():
                arcname = file_path.relative_to(model_path).as_posix()
                zf.write(file_path, arcname)
    return cached_pt


def _normalize_names(raw_names: Any) -> dict[int, str]:
    """Normalize Ultralytics model.names (dict or list) into {int: str}."""
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    return {}


def load_model() -> None:
    """Load the YOLO model once at startup and warm it up."""
    weights_path = _resolve_weights_path(MODEL_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    yolo = YOLO(str(weights_path))
    state.model = yolo
    state.device = device
    state.names = _normalize_names(yolo.names)
    state.resolved_weights = weights_path

    # Warm up the model with a blank 640x640 frame to reduce first-frame latency.
    dummy = np.zeros((INFERENCE_IMGSZ, INFERENCE_IMGSZ, 3), dtype=np.uint8)
    yolo.predict(source=dummy, imgsz=INFERENCE_IMGSZ, conf=DEFAULT_CONF, device=device, verbose=False)


def _clamp_conf(conf: float | None) -> float:
    if conf is None:
        return DEFAULT_CONF
    return max(0.05, min(0.99, float(conf)))


def run_inference(image_bgr: np.ndarray, conf: float = DEFAULT_CONF) -> dict[str, Any]:
    """Run YOLO detection at imgsz=640 and return structured detections + inference time."""
    if state.model is None:
        raise RuntimeError("Model is not loaded.")

    threshold = _clamp_conf(conf)
    height, width = image_bgr.shape[:2]

    t0 = time.perf_counter()
    results = state.model.predict(
        source=image_bgr,
        imgsz=INFERENCE_IMGSZ,
        conf=threshold,
        device=state.device,
        verbose=False,
    )
    inference_ms = (time.perf_counter() - t0) * 1000.0

    detections: list[dict[str, Any]] = []
    if results:
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxy_list = boxes.xyxy.cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            cls_list = boxes.cls.cpu().tolist()

            for xyxy, score, cls_raw in zip(xyxy_list, conf_list, cls_list):
                cls_id = int(cls_raw)
                label = state.names.get(cls_id, str(cls_id))
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                cx = round((x1 + x2) / 2.0, 2)
                cy = round((y1 + y2) / 2.0, 2)
                detections.append(
                    {
                        "label": label,
                        "confidence": round(float(score), 4),
                        "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                        "center": [cx, cy],
                    }
                )

    return {
        "detections": detections,
        "inference_ms": round(inference_ms, 2),
        "count": len(detections),
        "image_width": width,
        "image_height": height,
    }


def draw_annotations(image_bgr: np.ndarray, detections: list[dict[str, Any]]) -> np.ndarray:
    """Draw bounding boxes, labels, and confidence badges onto a BGR image."""
    annotated = image_bgr.copy()
    height, width = annotated.shape[:2]
    scale = max(0.5, min(width, height) / 720.0)
    thickness = max(2, int(round(2.5 * scale)))
    font_scale = max(0.5, 0.65 * scale)

    box_color = (72, 224, 118)  # BGR emerald green
    center_color = (0, 215, 255)  # BGR amber/gold center marker
    text_bg = (22, 101, 52)
    center_bg = (20, 28, 38)
    text_fg = (255, 255, 255)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det["bbox"]]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        if "center" in det and len(det["center"]) == 2:
            cx = int(round(det["center"][0]))
            cy = int(round(det["center"][1]))
        else:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
        cx = max(0, min(width - 1, cx))
        cy = max(0, min(height - 1, cy))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, thickness)

        # Draw center crosshair & dot
        cross = max(6, int(round(8 * scale)))
        cv2.line(annotated, (cx - cross, cy), (cx + cross, cy), center_color, thickness, cv2.LINE_AA)
        cv2.line(annotated, (cx, cy - cross), (cx, cy + cross), center_color, thickness, cv2.LINE_AA)
        cv2.circle(annotated, (cx, cy), max(3, int(round(4 * scale))), center_color, -1, cv2.LINE_AA)

        center_text = f"({cx}, {cy})"
        c_font = max(0.42, 0.5 * scale)
        (cw, ch), c_base = cv2.getTextSize(center_text, cv2.FONT_HERSHEY_SIMPLEX, c_font, 1)
        c_pad_x, c_pad_y = 5, 3
        cx1 = min(max(0, cx + cross + 4), max(0, width - cw - c_pad_x * 2))
        cy1 = max(0, min(height - ch - c_pad_y * 2, cy - (ch + c_pad_y * 2) // 2))
        cv2.rectangle(
            annotated,
            (cx1, cy1),
            (cx1 + cw + c_pad_x * 2, cy1 + ch + c_pad_y * 2),
            center_bg,
            -1,
        )
        cv2.putText(
            annotated,
            center_text,
            (cx1 + c_pad_x, cy1 + ch + c_pad_y - c_base // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            c_font,
            center_color,
            1,
            cv2.LINE_AA,
        )

        caption = f"{det['label']} {det['confidence'] * 100:.1f}%"
        (tw, th), baseline = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        pad_x, pad_y = 6, 4
        label_y2 = max(th + pad_y * 2, y1)
        label_y1 = max(0, label_y2 - th - pad_y * 2)
        label_x2 = min(width, x1 + tw + pad_x * 2)

        cv2.rectangle(annotated, (x1, label_y1), (label_x2, label_y2), text_bg, -1)
        cv2.putText(
            annotated,
            caption,
            (x1 + pad_x, label_y2 - pad_y - baseline // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            text_fg,
            2,
            cv2.LINE_AA,
        )

    return annotated


def _encode_jpeg_data_url(image_bgr: np.ndarray, quality: int = 85) -> str:
    ok, buf = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode annotated JPEG.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _decode_image_bytes(raw_bytes: bytes) -> np.ndarray | None:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _extract_ws_frame(text_payload: str) -> tuple[bytes | None, float | None, bool]:
    """Parse text WebSocket payload (JSON or raw base64). Returns (jpeg_bytes, conf, is_config_only)."""
    stripped = text_payload.strip()
    if not stripped:
        return None, None, False

    conf_override: float | None = None
    image_b64: str | None = None

    if stripped.startswith("{"):
        data = json.loads(stripped)
        if "conf" in data and data["conf"] is not None:
            conf_override = _clamp_conf(float(data["conf"]))
        if data.get("type") == "config" and "image" not in data and "frame" not in data:
            return None, conf_override, True
        image_b64 = data.get("image") or data.get("frame")
    else:
        image_b64 = stripped

    if not image_b64:
        return None, conf_override, False

    if "," in image_b64 and image_b64.startswith("data:"):
        image_b64 = image_b64.split(",", 1)[1]

    return base64.b64decode(image_b64), conf_override, False


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Corn Plant Detection API",
    description="Real-time corn plant detection powered by Ultralytics YOLO and FastAPI.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if state.model is not None else "loading",
        "model_loaded": state.model is not None,
        "device": state.device,
        "model_path": str(MODEL_PATH),
        "names": state.names,
        "imgsz": INFERENCE_IMGSZ,
        "default_conf": DEFAULT_CONF,
    }


@app.websocket("/ws/detect")
async def ws_detect(websocket: WebSocket, conf: float = Query(DEFAULT_CONF)) -> None:
    await websocket.accept()
    current_conf = _clamp_conf(conf)
    send_lock = asyncio.Lock()
    active_task: asyncio.Task[None] | None = None
    dropped_frames = 0

    async def process_and_reply(frame_bytes: bytes, frame_conf: float, dropped_since_last: int) -> None:
        try:
            image_bgr = _decode_image_bytes(frame_bytes)
            if image_bgr is None:
                async with send_lock:
                    await websocket.send_json({"error": "Invalid JPEG frame."})
                return

            payload = await asyncio.to_thread(run_inference, image_bgr, frame_conf)
            payload["dropped_frames"] = dropped_since_last
            async with send_lock:
                await websocket.send_json(payload)
        except WebSocketDisconnect:
            pass
        except RuntimeError:
            # Connection closed while sending.
            pass
        except Exception as exc:
            try:
                async with send_lock:
                    await websocket.send_json({"error": str(exc)})
            except Exception:
                pass

    try:
        while True:
            message = await websocket.receive()
            msg_type = message.get("type")
            if msg_type == "websocket.disconnect":
                break

            frame_bytes: bytes | None = None
            frame_conf = current_conf

            if message.get("bytes") is not None:
                frame_bytes = message["bytes"]
            elif message.get("text") is not None:
                try:
                    parsed_bytes, conf_override, is_config = _extract_ws_frame(message["text"])
                except Exception:
                    async with send_lock:
                        await websocket.send_json({"error": "Malformed text/JSON frame payload."})
                    continue

                if conf_override is not None:
                    current_conf = conf_override
                    frame_conf = current_conf
                if is_config or parsed_bytes is None:
                    continue
                frame_bytes = parsed_bytes

            if not frame_bytes:
                continue

            # Drop incoming frames while the previous frame is still running to avoid lag buildup.
            if active_task is not None and not active_task.done():
                dropped_frames += 1
                continue

            dropped_since_last = dropped_frames
            dropped_frames = 0
            active_task = asyncio.create_task(
                process_and_reply(frame_bytes, frame_conf, dropped_since_last)
            )
    except WebSocketDisconnect:
        pass
    finally:
        if active_task is not None and not active_task.done():
            active_task.cancel()


@app.post("/detect-image")
async def detect_image(
    file: UploadFile = File(...),
    conf: float | None = Query(None, ge=0.05, le=0.99),
    conf_form: float | None = Form(None, alias="conf"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    image_bgr = _decode_image_bytes(raw_bytes)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.")

    threshold = _clamp_conf(conf if conf is not None else conf_form)
    result = await asyncio.to_thread(run_inference, image_bgr, threshold)
    annotated = await asyncio.to_thread(draw_annotations, image_bgr, result["detections"])
    result["annotated_image"] = _encode_jpeg_data_url(annotated, quality=90)
    result["filename"] = file.filename
    return result


def _process_video_sync(input_path: Path, output_path: Path, threshold: float) -> dict[str, Any]:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail="Could not open uploaded video file.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or np.isnan(fps):
        fps = 24.0

    total_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    # Keep short clips frame-by-frame; stride longer videos so CPU inference completes promptly.
    max_processed_frames = 120
    process_stride = max(1, (total_reported + max_processed_frames - 1) // max_processed_frames) if total_reported > max_processed_frames else 1
    out_fps = max(1.0, float(fps) / process_stride)

    frame_results: list[dict[str, Any]] = []
    preview_frames: list[dict[str, Any]] = []
    inference_times: list[float] = []
    counts: list[int] = []
    sample_stride = max(1, (max_processed_frames if total_reported > max_processed_frames else max(1, total_reported)) // MAX_VIDEO_PREVIEW_FRAMES)

    writer: cv2.VideoWriter | None = None
    width = 0
    height = 0
    frame_idx = 0
    processed_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % process_stride != 0:
                frame_idx += 1
                continue

            if writer is None:
                height, width = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(output_path), fourcc, out_fps, (width, height))
                if not writer.isOpened():
                    raise RuntimeError("Failed to initialize OpenCV VideoWriter for annotated output.")

            res = run_inference(frame, threshold)
            annotated = draw_annotations(frame, res["detections"])
            writer.write(annotated)

            inference_times.append(res["inference_ms"])
            counts.append(res["count"])
            frame_results.append(
                {
                    "frame": frame_idx,
                    "timestamp_sec": round(frame_idx / fps, 2),
                    "count": res["count"],
                    "inference_ms": res["inference_ms"],
                    "detections": res["detections"],
                }
            )

            if processed_idx % sample_stride == 0 and len(preview_frames) < MAX_VIDEO_PREVIEW_FRAMES:
                # Resize preview frames to max 640px wide so response stays compact.
                preview_img = annotated
                if width > 640:
                    scale = 640.0 / width
                    preview_img = cv2.resize(
                        annotated, (640, max(1, int(round(height * scale)))), interpolation=cv2.INTER_AREA
                    )
                preview_frames.append(
                    {
                        "frame": frame_idx,
                        "timestamp_sec": round(frame_idx / fps, 2),
                        "count": res["count"],
                        "image": _encode_jpeg_data_url(preview_img, quality=78),
                    }
                )
            processed_idx += 1
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if processed_idx == 0:
        raise HTTPException(status_code=400, detail="Uploaded video contains no readable frames.")

    return {
        "total_frames": frame_idx,
        "processed_frames": processed_idx,
        "fps": round(float(fps), 2),
        "duration_sec": round(frame_idx / fps, 2),
        "avg_inference_ms": round(sum(inference_times) / len(inference_times), 2),
        "max_detections": max(counts),
        "avg_detections": round(sum(counts) / len(counts), 2),
        "frame_results": frame_results,
        "preview_frames": preview_frames,
    }


@app.post("/detect-video")
async def detect_video(
    file: UploadFile = File(...),
    conf: float | None = Query(None, ge=0.05, le=0.99),
    conf_form: float | None = Form(None, alias="conf"),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    threshold = _clamp_conf(conf if conf is not None else conf_form)
    suffix = Path(file.filename or "upload.mp4").suffix or ".mp4"
    video_id = uuid.uuid4().hex[:12]

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
        tmp_in.write(raw_bytes)
        input_path = Path(tmp_in.name)

    output_path = VIDEO_OUTPUT_DIR / f"annotated_{video_id}.mp4"
    try:
        summary = await asyncio.to_thread(_process_video_sync, input_path, output_path, threshold)
    finally:
        input_path.unlink(missing_ok=True)

    summary["video_url"] = f"/api/videos/{output_path.name}"
    summary["filename"] = file.filename
    return summary


@app.get("/api/videos/{filename}")
async def get_annotated_video(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = VIDEO_OUTPUT_DIR / safe_name
    if not target.exists() or not target.is_file():
        return JSONResponse(status_code=404, content={"detail": "Annotated video not found."})  # type: ignore[return-value]
    return FileResponse(target, media_type="video/mp4", filename=safe_name)


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
