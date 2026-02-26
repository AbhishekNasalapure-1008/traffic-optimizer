"""
main.py
──────────────────────────────────────────────────────────────────────────────
FastAPI application — Real-Time Traffic Optimization API
AMD Radeon Parallel Compute Hackathon Demo  v1.4.0
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import time
import random

from traffic_simulator import TrafficSimulator
from ai_model import train_model
from gpu_optimizer import GPUOptimizer
from benchmark import run_benchmark

# ── Application setup ─────────────────────────────────────────────────────────
app = FastAPI(
    title="Real-Time Traffic Optimization API",
    description=(
        "GPU-accelerated traffic signal optimization powered by AMD Radeon "
        "parallel compute (ROCm / HIP). Browse **/docs** for interactive docs."
    ),
    version="1.4.0",
)

# ── CORS — allow all origins for the hackathon demo ───────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Singletons — created ONCE when the server starts ─────────────────────────
simulator = TrafficSimulator()
predictor = train_model(n_samples=2000, verbose=True)   # AI model trained here
optimizer = GPUOptimizer(n_combinations=5_000)
# benchmark module uses its own shared GPUOptimizer instance


# ── Shared Pydantic schema ────────────────────────────────────────────────────
class TrafficInput(BaseModel):
    """Current vehicle counts on all four roads of the intersection."""
    roadA: int = Field(..., ge=0, le=500, example=120,
                       description="Vehicles currently on Road A")
    roadB: int = Field(..., ge=0, le=500, example=80,
                       description="Vehicles currently on Road B")
    roadC: int = Field(..., ge=0, le=500, example=200,
                       description="Vehicles currently on Road C")
    roadD: int = Field(..., ge=0, le=500, example=60,
                       description="Vehicles currently on Road D")


# ════════════════════════════════════════════════════════════════════════════════
# Endpoints
# ════════════════════════════════════════════════════════════════════════════════

# ── GET /  ───────────────────────────────────────────────────────────────────
@app.get("/", tags=["Health"])
def root():
    """Health-check / welcome endpoint."""
    return {"message": "Real-Time Traffic Optimization API Running"}


# ── GET /traffic  ─────────────────────────────────────────────────────────────
@app.get("/traffic", tags=["Traffic"])
def get_traffic(
    mode: str = Query(
        default="normal",
        description="Simulation mode: **normal** | **rush** | **emergency**",
        example="rush",
    )
):
    """
    Generate live vehicle counts for a 4-road intersection.

    | `mode`      | Description                                               |
    |-------------|-----------------------------------------------------------|
    | `normal`    | Typical daytime (A 50-120, B 40-100, C 60-140, D 30-90)  |
    | `rush`      | Peak-hour (A 150-250, B 120-200, C 180-260, D 100-180)   |
    | `emergency` | One road surges to 250-400; others stay 20-80            |
    """
    try:
        return simulator.generate_traffic(mode=mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# ── POST /predict  ────────────────────────────────────────────────────────────
@app.post("/predict", tags=["AI Prediction"])
def predict_traffic(traffic: TrafficInput):
    """
    Predict vehicle counts **5 minutes ahead** using the Random Forest model.

    The model is trained once at startup — each call is fast inference only.

    ### Request body
    ```json
    { "roadA": 120, "roadB": 80, "roadC": 200, "roadD": 60 }
    ```
    """
    traffic_dict = traffic.model_dump()
    try:
        predicted = predictor.predict_traffic(traffic_dict)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return {
        "input":      traffic_dict,
        "prediction": predicted,
        "horizon":    "5 minutes",
        "model":      "Random Forest Regressor",
    }


# ── POST /optimize  ───────────────────────────────────────────────────────────
@app.post("/optimize", tags=["GPU Optimization"])
def optimize_signals(traffic: TrafficInput):
    """
    Find the **best signal timing plan** using AMD Radeon-inspired parallel
    simulation.  Evaluates 5 000 timing combinations simultaneously via
    NumPy vectorisation and returns the plan with minimum waiting time.

    ### Request body
    ```json
    { "roadA": 120, "roadB": 80, "roadC": 200, "roadD": 60 }
    ```
    """
    traffic_dict = traffic.model_dump()
    try:
        result = optimizer.simulate_parallel(traffic_dict)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return {
        "input":                  traffic_dict,
        "best_timing":            result,
        "combinations_evaluated": optimizer.n,
    }


# ── POST /optimize/compare  ───────────────────────────────────────────────────
@app.post("/optimize/compare", tags=["GPU Optimization"])
def compare_cpu_vs_gpu(traffic: TrafficInput):
    """
    Run **both** the CPU sequential and GPU-parallel optimizers and return
    a side-by-side speed comparison showing the Radeon compute advantage.
    """
    traffic_dict = traffic.model_dump()
    try:
        cpu_result = optimizer.simulate_cpu(traffic_dict)
        gpu_result = optimizer.simulate_parallel(traffic_dict)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    speedup = round(
        cpu_result["elapsed_ms"] / max(gpu_result["elapsed_ms"], 0.001), 2
    )

    return {
        "input":                  traffic_dict,
        "cpu":                    cpu_result,
        "gpu_parallel":           gpu_result,
        "speedup_x":              speedup,
        "combinations_evaluated": optimizer.n,
    }


# ── POST /benchmark  ──────────────────────────────────────────────────────────
@app.post("/benchmark", tags=["Benchmark"])
def benchmark(traffic: TrafficInput):
    """
    Run a head-to-head benchmark: **CPU sequential** vs **GPU-parallel**
    signal simulation.

    This demonstrates the advantage of AMD Radeon parallel compute.
    Timing is measured with `time.perf_counter()` for nanosecond precision.

    ### Request body
    ```json
    { "roadA": 120, "roadB": 80, "roadC": 200, "roadD": 60 }
    ```

    ### Response
    ```json
    {
      "cpu_time": 0.025,
      "gpu_time": 0.002,
      "speedup":  12.5,
      "cpu_result": { "roadA": 30, "roadB": 25, ... },
      "gpu_result": { "roadA": 28, "roadB": 22, ... },
      "combinations_tested": 5000,
      "note": "GPU was 12.5x faster than CPU."
    }
    ```
    """
    traffic_dict = traffic.model_dump()
    try:
        result = run_benchmark(traffic_dict)
    except KeyError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return result


# ── GET /simulate  ────────────────────────────────────────────────────────────
@app.get("/simulate", tags=["Traffic"])
def simulate_traffic(intersections: int = 10, vehicles: int = 500):
    """Simulate traffic flow across N intersections with V vehicles."""
    if not (1 <= intersections <= 100):
        raise HTTPException(status_code=400, detail="intersections must be 1-100")
    if not (1 <= vehicles <= 10_000):
        raise HTTPException(status_code=400, detail="vehicles must be 1-10 000")

    data = simulator.generate(intersections=intersections, vehicles=vehicles)
    return {
        "status":        "ok",
        "intersections": intersections,
        "vehicles":      vehicles,
        "data":          data,
    }


# ── GET /stats  ───────────────────────────────────────────────────────────────
@app.get("/stats", tags=["Traffic"])
def system_stats():
    """Return simulated live system statistics (GPU %, wait time, etc.)."""
    return {
        "status":               "ok",
        "active_intersections": random.randint(8, 20),
        "vehicles_tracked":     random.randint(300, 1500),
        "avg_wait_time_sec":    round(random.uniform(10, 60), 1),
        "optimization_cycles":  random.randint(100, 500),
        "gpu_utilization_pct":  round(random.uniform(60, 95), 1),
        "timestamp":            time.time(),
    }


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
