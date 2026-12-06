---
emoji: 🏸
emoji: 🏸
colorFrom: blue
colorTo: green
sdk: static
app_build_command: cd frontend && npm ci && npm run build
app_file: frontend/dist/index.html
pinned: false
---

# RallyAI
## AI-Powered Badminton Singles Performance Analysis

RallyAI is a computer-vision application for analyzing badminton singles gameplay videos.

### Features
- Player detection using Roboflow
- Player tracking and court-coordinate extraction
- Near-side and far-side movement analysis
- Speed and acceleration estimation
- Court-position and footwork-zone summaries
- Time-aware movement sequence generation
- Annotated video and performance dashboard

### Technology
- React, Vite, Recharts
- Python, FastAPI, Uvicorn
- Roboflow Inference
- OpenCV, NumPy, Pandas
- FFmpeg

### Example processing results

Results from one completed approximately 60-second test video:

| Measurement | Result |
|---|---:|
| Source frame rate | 30 FPS |
| Inference sampling rate | 15 FPS |
| Sampled frames | 901 |
| Coordinate records | 1,428 |
| Movement records | 1,454 |
| Generated sequences | 69 |
| Frames per sequence | 60 |
| Features per frame | 11 |

These are results from a specific test run, not guaranteed benchmarks. Speed estimates may be affected by coordinate noise.

### Footwork model status

The current live footwork summaries use spatial court-position classification. The separately trained seven-class YOLOv8n footwork model remains experimental and is not the active live classifier.

### Installation

Python 3.12 and Node.js with npm are required.

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install Python requirements using `pip install -r requirements.txt`.
4. Create a local `.env` file from `.env.example`.
5. Add your Roboflow API key to the local environment.
6. Start the backend using:

   `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`

7. Start the frontend from its directory using:

   `npm ci`

   `npm run dev`

### Hugging Face deployment

This repository is configured for a Hugging Face Static Space.

The frontend is built using:

`cd frontend && npm ci && npm run build`

The generated entry point is:

`frontend/dist/index.html`

The Static Space hosts the frontend only. The FastAPI backend requires a separately accessible service.

Configure the frontend API URL through the Hugging Face Space variable `RALLYAI_API_URL`.

Configure backend CORS using `RALLYAI_FRONTEND_ORIGINS`.

Keep the Roboflow API key in the backend environment. Never commit actual credentials.

### Repository exclusions

Uploaded videos, datasets, generated results, experimental archives, model weights and local environment files are excluded from the source repository.

### Project status

RallyAI is an ongoing prototype. Computer-vision tracking and court-coordinate measurements have practical accuracy limitations and should be interpreted accordingly.

## Previous Tracking Development
This repository also preserves the earlier V5 and V6 badminton player-tracking pipelines, including tracking utilities, movement analysis and diagnostic scripts.
