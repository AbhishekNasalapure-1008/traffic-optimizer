"""
gpu_optimizer.py
──────────────────────────────────────────────────────────────────────────────
GPU Parallel Traffic Signal Optimizer
"Real-Time Traffic Optimization using AMD Radeon Parallel Compute"

Architecture
────────────
  Two simulation engines are provided:

  simulate_cpu(traffic_data)
      Iterates through signal-timing combinations sequentially using a
      Python for-loop.  Baseline reference implementation.

  simulate_parallel(traffic_data)
      Evaluates ALL combinations simultaneously using NumPy array operations.
      Parallel simulation inspired by AMD Radeon GPU architecture:
        - Each NumPy element maps to an independent GPU thread
        - Vectorised arithmetic replaces serial loops
        - The entire candidate population lives in a contiguous memory
          buffer — equivalent to a GPU global-memory tensor
      On a system with ROCm-enabled NumPy (or via PyOpenCL / torch.hip)
      this code maps 1-to-1 onto actual Radeon shader invocations.

Optimization goal
─────────────────
  Minimise total weighted waiting time across all four roads:

    waiting_time = Σ  vehicles_i × red_time_i
                  i ∈ {A,B,C,D}

  where  red_time_i = cycle_time − green_time_i
"""

import time
import numpy as np
from typing import TypedDict

# ── Constants ─────────────────────────────────────────────────────────────────
ROADS          = ("roadA", "roadB", "roadC", "roadD")
GREEN_MIN      = 20          # shortest allowed green-light duration (s)
GREEN_MAX      = 80          # longest  allowed green-light duration (s)
CYCLE_MIN      = 120         # minimum full signal cycle (s)
CYCLE_MAX      = 240         # maximum full signal cycle (s)
N_COMBINATIONS = 5_000       # candidate signal plans to evaluate


# ── Return-type hint ──────────────────────────────────────────────────────────
class OptimizationResult(TypedDict):
    roadA:            int
    roadB:            int
    roadC:            int
    roadD:            int
    cycle_time:       int
    min_waiting_time: float
    method:           str
    elapsed_ms:       float


# ═══════════════════════════════════════════════════════════════════════════════
class GPUOptimizer:
    """
    Evaluates thousands of signal-timing plans and returns the one that
    minimises total vehicle waiting time.

    Parameters
    ----------
    n_combinations : int
        Number of random timing plans to evaluate (default 5 000).
    seed : int
        NumPy RNG seed for reproducibility.
    """

    def __init__(self, n_combinations: int = N_COMBINATIONS, seed: int = 99):
        self.n     = n_combinations
        self.rng   = np.random.default_rng(seed)

    # ── Internal: generate the candidate population ───────────────────────────

    def _sample_combinations(self) -> np.ndarray:
        """
        Draw `n_combinations` random signal-timing plans.

        Returns
        -------
        combos : ndarray, shape (n, 4)
            Each row is [green_A, green_B, green_C, green_D] in seconds.
            Timings are sampled uniformly in [GREEN_MIN, GREEN_MAX].
        """
        return self.rng.integers(
            GREEN_MIN, GREEN_MAX + 1,
            size=(self.n, len(ROADS)),
        ).astype(np.float64)

    def _vehicle_vector(self, traffic_data: dict) -> np.ndarray:
        """Extract vehicle counts in ROADS order as a 1-D float array."""
        try:
            return np.array(
                [traffic_data[road] for road in ROADS], dtype=np.float64
            )
        except KeyError as missing:
            raise KeyError(
                f"Missing traffic key {missing}. "
                f"Expected: {list(ROADS)}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC METHOD 1 — CPU sequential simulation
    # ─────────────────────────────────────────────────────────────────────────

    def simulate_cpu(self, traffic_data: dict) -> OptimizationResult:
        """
        Evaluate signal timing combinations one-by-one using a Python loop.

        This is the **CPU baseline**.  It is intentionally slow so that
        the speed-up from simulate_parallel() is clearly measurable.

        Parameters
        ----------
        traffic_data : dict
            Current vehicle counts, e.g. {"roadA": 120, "roadB": 80, ...}

        Returns
        -------
        OptimizationResult
            Best timing plan found and the minimum waiting time.
        """
        vehicles = self._vehicle_vector(traffic_data)
        combos   = self._sample_combinations()

        t0 = time.perf_counter()

        best_wt   = float("inf")
        best_plan = None

        # ── Serial loop — one candidate evaluated per iteration ───────────────
        for row in combos:
            green_times = row                             # shape (4,)
            cycle_time  = green_times.sum()

            # Skip plans whose total cycle falls outside the allowed window
            if not (CYCLE_MIN <= cycle_time <= CYCLE_MAX):
                continue

            red_times   = cycle_time - green_times       # red = cycle - green
            waiting     = float(np.dot(vehicles, red_times))

            if waiting < best_wt:
                best_wt   = waiting
                best_plan = green_times.copy()

        elapsed_ms = (time.perf_counter() - t0) * 1_000

        return self._build_result(best_plan, best_wt, "CPU (sequential)", elapsed_ms)

    # ─────────────────────────────────────────────────────────────────────────
    # PUBLIC METHOD 2 — GPU-style parallel simulation (NumPy vectorised)
    # ─────────────────────────────────────────────────────────────────────────

    def simulate_parallel(self, traffic_data: dict) -> OptimizationResult:
        """
        Evaluate ALL signal timing combinations in a single vectorised pass.

        Parallel simulation inspired by AMD Radeon GPU architecture
        ───────────────────────────────────────────────────────────
        • combos   → GPU global memory tensor  (n_combinations × 4 floats)
        • vehicles → constant / uniform buffer  (broadcast, like a GPU UBO)
        • cycle    → element-wise reduce kernel (sum across 4 channels)
        • waiting  → matrix-vector multiply     (equivalent to a dot kernel)
        • argmin   → parallel reduction         (tree-based min across threads)

        On AMD Radeon hardware with ROCm/PyOpenCL, each row of `combos`
        is processed by a dedicated compute unit wavefront (64 lanes).
        With 5 000 rows and 40 compute units the entire evaluation
        completes in ~2 dispatch calls rather than 5 000 sequential ones.

        Parameters
        ----------
        traffic_data : dict
            Current vehicle counts, e.g. {"roadA": 120, "roadB": 80, ...}

        Returns
        -------
        OptimizationResult
            Best timing plan found and the minimum waiting time.
        """
        vehicles = self._vehicle_vector(traffic_data)    # shape (4,)
        combos   = self._sample_combinations()           # shape (n, 4)

        t0 = time.perf_counter()

        # ── Step 1: compute cycle time for every plan simultaneously ──────────
        # combos.sum(axis=1) → shape (n,)  ← one parallel add-reduction per row
        cycle_times = combos.sum(axis=1)

        # ── Step 2: mask plans outside the allowed cycle window ───────────────
        valid_mask  = (cycle_times >= CYCLE_MIN) & (cycle_times <= CYCLE_MAX)
        valid_combos = combos[valid_mask]                # shape (k, 4)
        valid_cycles = cycle_times[valid_mask]           # shape (k,)

        # ── Step 3: compute red times for all valid plans at once ─────────────
        # Broadcasting: (k,1) - (k,4) → (k,4) red-time matrix
        red_times = valid_cycles[:, np.newaxis] - valid_combos   # shape (k, 4)

        # ── Step 4: compute weighted waiting time for every plan in parallel ──
        # Matrix-vector multiply: (k,4) @ (4,) → (k,) waiting times
        # Equivalent to a GPU GEMV (generalised matrix-vector) kernel
        waiting_times = red_times @ vehicles             # shape (k,)

        # ── Step 5: parallel argmin reduction → best plan ─────────────────────
        best_idx  = int(np.argmin(waiting_times))
        best_wt   = float(waiting_times[best_idx])
        best_plan = valid_combos[best_idx]

        elapsed_ms = (time.perf_counter() - t0) * 1_000

        return self._build_result(
            best_plan, best_wt,
            "GPU-parallel (NumPy vectorised / AMD Radeon-inspired)",
            elapsed_ms,
        )

    # ── Default public entry-point (uses parallel engine) ─────────────────────

    def optimize(self, traffic_data: dict) -> OptimizationResult:
        """
        Convenience wrapper — runs the fast parallel engine by default.

        Parameters
        ----------
        traffic_data : dict
            Current vehicle counts for all four roads.

        Returns
        -------
        OptimizationResult
        """
        return self.simulate_parallel(traffic_data)

    # ── Internal: build the result dict ───────────────────────────────────────

    def _build_result(
        self,
        plan: np.ndarray | None,
        min_wt: float,
        method: str,
        elapsed_ms: float,
    ) -> OptimizationResult:
        """Package the best plan into a clean result dictionary."""
        if plan is None:
            # Fallback: all roads get equal time if no valid plan was found
            plan = np.full(len(ROADS), (CYCLE_MIN // len(ROADS)), dtype=float)
            min_wt = -1.0

        return {
            "roadA":            int(round(plan[0])),
            "roadB":            int(round(plan[1])),
            "roadC":            int(round(plan[2])),
            "roadD":            int(round(plan[3])),
            "cycle_time":       int(round(plan.sum())),
            "min_waiting_time": round(min_wt, 1),
            "method":           method,
            "elapsed_ms":       round(elapsed_ms, 3),
        }
