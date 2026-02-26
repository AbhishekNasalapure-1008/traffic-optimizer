# Real-Time Traffic Optimization using AMD Radeon Parallel Compute

## 🚦 Project Overview

A hackathon demonstration of GPU-accelerated real-time traffic signal optimization powered by **AMD Radeon parallel compute (ROCm/HIP)**. The system ingests live (or simulated) traffic data, runs an AI inference pipeline, and applies a genetic-algorithm optimizer on the AMD GPU to compute optimal green-light timings — all exposed through a FastAPI REST API and a real-time web dashboard.

---

## 🏗 Architecture

```
traffic-optimizer/
│
├── backend/
│   ├── main.py              # FastAPI application + all REST endpoints
│   ├── traffic_simulator.py # Synthetic traffic data generator (NumPy)
│   ├── ai_model.py          # scikit-learn Gradient Boosting signal predictor
│   ├── gpu_optimizer.py     # AMD ROCm / OpenCL genetic-algorithm optimizer
│   ├── benchmark.py         # CPU vs GPU performance benchmarks
│   └── requirements.txt     # Python dependencies
│
├── frontend/
│   ├── index.html           # Single-page dashboard
│   ├── style.css            # Dark-mode UI with AMD colour palette
│   └── script.js            # Real-time charts + API polling
│
└── README.md
```

---

## ✨ Key Features

| Feature | Detail |
|---|---|
| Real-time simulation | NumPy-vectorised traffic generator, up to 10 000 vehicles |
| AI prediction | Gradient Boosting model predicting optimal green-signal duration |
| GPU optimization | Genetic Algorithm running on AMD Radeon via ROCm/OpenCL |
| Benchmarking | Live CPU vs GPU speed-up metrics |
| REST API | FastAPI with auto-generated Swagger docs |
| Live dashboard | Animated bar/line charts, auto-polling every 3 s |

---

## ⚙️ Installation

### Prerequisites
- Python 3.10+
- *(Optional)* AMD ROCm drivers for true GPU acceleration

### 1 — Clone & enter the project
```bash
git clone <your-repo-url>
cd traffic-optimizer/backend
```

### 2 — Create a virtual environment
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
```

### 3 — Install dependencies
```bash
pip install -r requirements.txt
```

*(Optional — for AMD GPU acceleration)*
```bash
pip install pyopencl
```

---

## 🚀 Running the Server

```bash
uvicorn main:app --reload
```

The API will be live at **http://127.0.0.1:8000**

Interactive Swagger docs: **http://127.0.0.1:8000/docs**

---

## 🌐 Opening the Dashboard

Open `frontend/index.html` directly in your browser **after** the server is running.  
The dashboard will auto-connect to `http://127.0.0.1:8000` and begin streaming live data.

---

## 📡 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Health check |
| GET | `/simulate` | Generate traffic data |
| GET | `/optimize` | Run AI + GPU signal optimizer |
| GET | `/benchmark` | CPU vs GPU benchmark results |
| GET | `/stats` | Live system statistics |

---

## 🔧 Tech Stack

- **Backend** — Python, FastAPI, Uvicorn
- **AI / ML** — scikit-learn (Gradient Boosting Regressor)
- **Compute** — NumPy · AMD ROCm · PyOpenCL
- **Frontend** — Vanilla JS, Chart.js, CSS3

---

## 👥 Team

Built with ❤️ for the AMD Hackathon — *leveraging the power of Radeon parallel compute to make cities smarter.*
