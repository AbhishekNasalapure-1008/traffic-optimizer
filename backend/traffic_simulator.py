"""
traffic_simulator.py
──────────────────────────────────────────────────────────────────────────────
Simulates a 4-road intersection (Road A / B / C / D) for the
"Real-Time Traffic Optimization using AMD Radeon Parallel Compute" project.

Supported traffic modes
────────────────────────
  NORMAL     – typical daytime flow
  RUSH_HOUR  – morning / evening peak congestion
  EMERGENCY  – one road overwhelmed (accident, event, etc.)

Usage
─────
  from traffic_simulator import TrafficSimulator
  sim  = TrafficSimulator()
  data = sim.generate_traffic(mode="rush")
"""

import random
from datetime import datetime, timezone
from typing import Literal

# ── Type alias for the three accepted mode strings ────────────────────────────
TrafficMode = Literal["normal", "rush", "emergency"]


# ── Per-road vehicle-count ranges for each mode ───────────────────────────────
#
# Structure: { mode: { road: (min_vehicles, max_vehicles) } }
#
TRAFFIC_RANGES: dict[str, dict[str, tuple[int, int]]] = {
    "normal": {
        "roadA": (50,  120),
        "roadB": (40,  100),
        "roadC": (60,  140),
        "roadD": (30,   90),
    },
    "rush": {
        "roadA": (150, 250),
        "roadB": (120, 200),
        "roadC": (180, 260),   # widened to 260 for realism; clipped below
        "roadD": (100, 180),
    },
    "emergency": {
        # Will be populated dynamically — one road gets the surge range.
        "roadA": (20,  80),
        "roadB": (20,  80),
        "roadC": (20,  80),
        "roadD": (20,  80),
    },
}

# Vehicle count hard limits (safety clamp applied to every generated value)
GLOBAL_MIN = 10
GLOBAL_MAX = 400          # 250–400 allowed in EMERGENCY surge


class TrafficSimulator:
    """
    Generates dynamic vehicle-count data for a 4-road intersection.

    The class is stateless between calls so multiple FastAPI workers can
    share a single instance safely.
    """

    # All four road identifiers — order is preserved in the returned dict
    ROADS = ("roadA", "roadB", "roadC", "roadD")

    # ── Public API ─────────────────────────────────────────────────────────────

    def generate_traffic(self, mode: str = "normal") -> dict:
        """
        Generate vehicle counts for all four roads based on the chosen mode.

        Parameters
        ----------
        mode : str
            One of ``"normal"``, ``"rush"``, or ``"emergency"``
            (case-insensitive). Defaults to ``"normal"``.

        Returns
        -------
        dict
            {
              "roadA"      : <int>,   # vehicles on Road A
              "roadB"      : <int>,   # vehicles on Road B
              "roadC"      : <int>,   # vehicles on Road C
              "roadD"      : <int>,   # vehicles on Road D
              "mode"       : <str>,   # normalised mode name
              "timestamp"  : <str>    # ISO-8601 UTC timestamp
            }

        Raises
        ------
        ValueError
            If an unknown mode string is supplied.
        """
        # ── Normalise and validate mode ────────────────────────────────────────
        normalised = mode.strip().lower()
        if normalised not in ("normal", "rush", "emergency"):
            raise ValueError(
                f"Unknown traffic mode '{mode}'. "
                "Choose from: 'normal', 'rush', 'emergency'."
            )

        # ── Dispatch to the appropriate generator ─────────────────────────────
        if normalised == "normal":
            counts = self._generate_normal()
        elif normalised == "rush":
            counts = self._generate_rush()
        else:
            counts = self._generate_emergency()

        # ── Build and return the response payload ──────────────────────────────
        return {
            **counts,                                     # roadA … roadD counts
            "mode":      normalised,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    # ── Private generators ─────────────────────────────────────────────────────

    def _sample(self, road: str, mode: str) -> int:
        """
        Draw a random integer from the configured range for *road* in *mode*
        and clamp it to [GLOBAL_MIN, GLOBAL_MAX].
        """
        lo, hi = TRAFFIC_RANGES[mode][road]
        return max(GLOBAL_MIN, min(GLOBAL_MAX, random.randint(lo, hi)))

    def _generate_normal(self) -> dict[str, int]:
        """NORMAL mode — typical daytime congestion levels."""
        return {road: self._sample(road, "normal") for road in self.ROADS}

    def _generate_rush(self) -> dict[str, int]:
        """RUSH_HOUR mode — all roads under heavy peak-hour load."""
        return {road: self._sample(road, "rush") for road in self.ROADS}

    def _generate_emergency(self) -> dict[str, int]:
        """
        EMERGENCY mode — one randomly selected road receives a surge of
        250–400 vehicles; the remaining three roads stay at 20–80.
        """
        # Pick the road that will be overwhelmed
        surge_road = random.choice(self.ROADS)

        counts: dict[str, int] = {}
        for road in self.ROADS:
            if road == surge_road:
                # Surge road: 250–400 vehicles
                counts[road] = max(GLOBAL_MIN, min(GLOBAL_MAX,
                                                    random.randint(250, 400)))
            else:
                # Remaining roads: 20–80 vehicles
                counts[road] = self._sample(road, "emergency")

        return counts
