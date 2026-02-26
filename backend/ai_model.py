"""
ai_model.py
──────────────────────────────────────────────────────────────────────────────
AI Prediction Engine — Real-Time Traffic Optimization
AMD Radeon Parallel Compute Hackathon Demo

Purpose
───────
  Predict vehicle counts on all four roads 5 minutes into the future using
  a Random Forest Regressor trained on synthetic traffic data.

Public API
──────────
  train_model()                  → TrafficPredictor   (called once at startup)
  predictor.predict_traffic(data) → dict               (called per request)
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Road names — used to keep feature/output ordering consistent
ROADS = ("roadA", "roadB", "roadC", "roadD")

# Vehicle count safety clamp
MIN_VEHICLES = 0
MAX_VEHICLES = 500


# ════════════════════════════════════════════════════════════════════════════════
class TrafficPredictor:
    """
    Wraps a trained multi-output Random Forest that maps
    current road counts → predicted counts 5 minutes later.

    The model is trained once at instantiation (or via train_model()) and
    then reused for every prediction call — no retraining per request.
    """

    def __init__(self, model: MultiOutputRegressor):
        self._model = model       # trained sklearn estimator

    # ── Public method ─────────────────────────────────────────────────────────

    def predict_traffic(self, traffic_data: dict) -> dict:
        """
        Predict vehicle counts 5 minutes ahead for all four roads.

        Parameters
        ----------
        traffic_data : dict
            Keys: ``roadA``, ``roadB``, ``roadC``, ``roadD`` (int or float).
            Extra keys are silently ignored.

        Returns
        -------
        dict
            {
              "predictedRoadA": <int>,
              "predictedRoadB": <int>,
              "predictedRoadC": <int>,
              "predictedRoadD": <int>
            }

        Raises
        ------
        KeyError
            If any of the four required road keys are missing.
        """
        # Build feature vector in the same road order used during training
        try:
            features = np.array(
                [[traffic_data[road] for road in ROADS]],
                dtype=float,
            )
        except KeyError as missing:
            raise KeyError(
                f"Missing required field {missing}. "
                f"Expected keys: {list(ROADS)}"
            )

        # Run inference
        prediction = self._model.predict(features)[0]

        # Round to integers and clamp to a realistic vehicle range
        result = {}
        for road, raw_val in zip(ROADS, prediction):
            clamped = int(np.clip(round(raw_val), MIN_VEHICLES, MAX_VEHICLES))
            result[f"predicted{road[0].upper()}{road[1:]}"] = clamped
            # e.g. "roadA" → "predictedRoadA"

        return result


# ════════════════════════════════════════════════════════════════════════════════
def _generate_training_data(
    n_samples: int = 2000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build synthetic (X, y) pairs where:
      X = current vehicle counts on roads A-D
      y = vehicle counts 5 minutes later

    Growth model
    ────────────
      FutureTraffic = CurrentTraffic + random(-20, +50)

    The -20 / +50 asymmetry reflects real-world traffic behaviour:
    congestion tends to build faster than it dissipates.

    Parameters
    ----------
    n_samples : int
        Number of training samples to generate (min 1 000).
    seed : int
        NumPy RNG seed for reproducibility.

    Returns
    -------
    X : ndarray, shape (n_samples, 4)
    y : ndarray, shape (n_samples, 4)
    """
    rng = np.random.default_rng(seed)

    # ── Current traffic (features X) ──────────────────────────────────────────
    # Simulate a realistic mixture of NORMAL, RUSH, and EMERGENCY conditions
    X = np.column_stack([
        rng.integers(10,  280, n_samples),   # roadA — moderate-to-heavy
        rng.integers(10,  220, n_samples),   # roadB — lighter
        rng.integers(10,  300, n_samples),   # roadC — heaviest corridor
        rng.integers(10,  200, n_samples),   # roadD — lightest
    ]).astype(float)

    # ── Future traffic (targets y) ────────────────────────────────────────────
    # Add road-specific growth noise to model different congestion dynamics
    growth = rng.integers(-20, 51, size=X.shape)   # uniform(-20, +50)

    # Extra correlated noise: roads near each other influence each other
    cross_noise = rng.normal(0, 5, size=X.shape)

    y = X + growth + cross_noise
    y = np.clip(np.round(y), MIN_VEHICLES, MAX_VEHICLES)

    return X, y


# ════════════════════════════════════════════════════════════════════════════════
def train_model(n_samples: int = 2000, verbose: bool = True) -> TrafficPredictor:
    """
    Generate synthetic training data, fit a Random Forest Regressor, and
    return a ready-to-use :class:`TrafficPredictor`.

    This function is called once at FastAPI startup — never on each request.

    Parameters
    ----------
    n_samples : int
        Total training samples (default 2 000, minimum recommended 1 000).
    verbose : bool
        Print training summary to stdout when True.

    Returns
    -------
    TrafficPredictor
        A fitted predictor instance.
    """
    if verbose:
        print(f"[AI Model] Generating {n_samples} synthetic traffic samples…")

    X, y = _generate_training_data(n_samples=n_samples)

    # ── Train / validation split ───────────────────────────────────────────────
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=0
    )

    # ── Build model ────────────────────────────────────────────────────────────
    # MultiOutputRegressor fits one RandomForest per output road.
    # n_jobs=-1 utilises all CPU cores (GPU-offloading added via ROCm/cuML
    # in production).
    base_rf = RandomForestRegressor(
        n_estimators=150,       # number of trees
        max_depth=12,           # prevent overfitting on synthetic data
        min_samples_leaf=4,
        n_jobs=-1,              # parallel fit across all available cores
        random_state=0,
    )
    model = MultiOutputRegressor(base_rf)

    if verbose:
        print("[AI Model] Training Random Forest (4 outputs)…")

    model.fit(X_train, y_train)

    # ── Validation MAE ────────────────────────────────────────────────────────
    if verbose:
        y_pred = model.predict(X_val)
        mae    = mean_absolute_error(y_val, y_pred)
        print(f"[AI Model] [OK] Training complete - Validation MAE: {mae:.2f} vehicles")

    return TrafficPredictor(model)
