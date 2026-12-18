# CornVision AI — Real-Time Corn Plant Detection

A real-time corn plant detection web application built with **FastAPI**, **Ultralytics YOLO** (`best.pt`), **WebSockets**, and plain **HTML/CSS/JS**.

## Features

- **Real-time webcam detection** over WebSocket (`/ws/detect`) at ~8 FPS with frame resizing (`max 640px`) and automatic frame-dropping when the previous inference is still running to prevent lag buildup.
- **Auto device selection**: automatically runs on CUDA GPU if available, otherwise CPU.
- **Dynamic class labels**: uses `model.names` directly from `best.pt` (`imgsz=640`, default `conf=0.4`).
- **Interactive controls**: Start/Stop camera, camera selector dropdown, live confidence slider (`0.1–0.9`), one-click annotated snapshot download, and an Image/Video upload tab (`/detect-image`, `/detect-video`).
- **Resilient UX**: dark responsive UI, live FPS / inference latency / plant count HUD, camera permission error handling, and automatic WebSocket reconnection.

## Project Structure

```text
corn_model/
├── best.pt                  # Ultralytics YOLO trained weights
├── main.py                  # Root ASGI entrypoint (`uvicorn main:app --reload`)
├── requirements.txt         # Python dependencies
├── README.md
├── backend/
│   └── main.py              # FastAPI app, YOLO inference, WebSocket & REST endpoints
└── frontend/
    ├── index.html           # Web UI structure
    ├── style.css            # Responsive dark-theme styling
    └── script.js            # Webcam capture, WebSocket client, canvas overlay & uploads
```

## Setup & Run

1. **Install dependencies** (Python 3.10+ recommended):

   ```bash
   pip install -r requirements.txt
   ```

2. **Verify `best.pt`** is placed in the project root (`corn_model/best.pt`).

3. **Start the server** (serves both the API and the frontend):

   ```bash
   uvicorn main:app --reload
   ```

   *(You can also run `uvicorn main:app --reload` from inside `backend/`.)*

4. **Open the app** in your browser at:

   ```text
   http://127.0.0.1:8000
   ```

## API Endpoints

| Endpoint | Method / Protocol | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the frontend web app (`frontend/index.html`) |
| `/health` | `GET` | Returns model status, compute device (`cuda`/`cpu`), `model.names`, and config |
| `/ws/detect?conf=0.4` | `WebSocket` | Accepts binary JPEG or base64/JSON frames; returns `{detections, inference_ms, count, image_width, image_height}` |
| `/detect-image?conf=0.4` | `POST` (`multipart/form-data`) | Detects corn plants in an uploaded image and returns detections + annotated JPEG |
| `/detect-video?conf=0.4` | `POST` (`multipart/form-data`) | Processes an uploaded short video and returns summary stats, preview frames, and annotated MP4 download |
