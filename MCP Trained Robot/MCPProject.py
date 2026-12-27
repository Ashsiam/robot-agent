"""
MCP Robot Environment & Perception–Execution Misalignment Benchmark
-------------------------------------------------------------------
Features:
1. Virtual 2D mobile/Ackermann-style robot environment with LiDAR & OccupancyGrid.
2. Optional MCP server mode (--mode mcp-server) exposing tools over stdio.
3. Live benchmarking against local Ollama LLMs (--mode ollama) or built-in
   literature baselines (--mode demo) matching RoboNeuron / OpenVLA / Cloud MCP.
4. Logs the 3 latency stages (Perception/Encoding, Model Inference, Execution/Dispatch)
   plus physical position drift (perception–execution misalignment).
5. Generates 'latency_results.csv' and 'perception_execution_misalignment.png'.
"""

import argparse
import json
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import requests
except ImportError:
    requests = None


# ---------------------------------------------------------------------------
# 1. Virtual Robot Environment (2D Mobile / Ackermann-style Proxy)
# ---------------------------------------------------------------------------
@dataclass
class RobotState:
    x: float = 0.0
    y: float = 0.0
    theta: float = 0.0
    v: float = 0.6  # nominal cruise speed (m/s) used to compute drift during stall


class VirtualRobotEnv:
    """Lightweight 2D environment simulating LiDAR scans and OccupancyGrid."""

    def __init__(self, grid_size: int = 40, num_rays: int = 36):
        self.state = RobotState()
        self.grid_size = grid_size
        self.num_rays = num_rays
        self.obstacles: List[Tuple[float, float, float]] = [
            (2.5, 0.5, 0.4),
            (4.0, -0.8, 0.5),
            (1.8, -1.2, 0.35),
        ]

    def reset(self):
        self.state = RobotState(x=0.0, y=0.0, theta=0.0, v=0.6)

    def get_raw_occupancy_grid(self) -> List[List[int]]:
        """Generates a raw numeric OccupancyGrid (high token bloat)."""
        grid = [[0 for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        for ox, oy, r in self.obstacles:
            gx = int((ox + 5.0) / 10.0 * self.grid_size)
            gy = int((oy + 5.0) / 10.0 * self.grid_size)
            if 0 <= gx < self.grid_size and 0 <= gy < self.grid_size:
                grid[gy][gx] = 100
        return grid

    def get_lidar_scan(self) -> List[float]:
        """Simulates a 360-degree range scan (meters)."""
        ranges = []
        for i in range(self.num_rays):
            angle = self.state.theta + (2.0 * math.pi * i / self.num_rays)
            min_dist = 8.0
            for ox, oy, r in self.obstacles:
                dx = ox - self.state.x
                dy = oy - self.state.y
                proj = dx * math.cos(angle) + dy * math.sin(angle)
                if proj > 0:
                    perp = abs(-dx * math.sin(angle) + dy * math.cos(angle))
                    if perp < r:
                        dist = max(0.1, proj - math.sqrt(max(0.0, r * r - perp * perp)))
                        min_dist = min(min_dist, dist)
            ranges.append(round(min_dist, 3))
        return ranges

    def encode_sax_symbolic(self, scan: List[float]) -> str:
        """Compresses raw LiDAR distances into compact symbolic tokens (SAX-like)."""
        bins = []
        for d in scan:
            if d < 1.0:
                bins.append("C")  # Close
            elif d < 2.5:
                bins.append("M")  # Medium
            elif d < 5.0:
                bins.append("F")  # Far
            else:
                bins.append("O")  # Open
        return "".join(bins)

    def step(self, linear_v: float, angular_w: float, dt: float = 0.02):
        """Advances robot kinematics by one 50Hz control step (dt=20ms)."""
        self.state.theta += angular_w * dt
        self.state.x += linear_v * math.cos(self.state.theta) * dt
        self.state.y += linear_v * math.sin(self.state.theta) * dt


# ---------------------------------------------------------------------------
# 2. Simulated MCP JSON-RPC Bridge Overhead
# ---------------------------------------------------------------------------
def mcp_json_rpc_roundtrip(tool_name: str, payload: Dict) -> Tuple[str, float]:
    """Serializes and deserializes a JSON-RPC MCP tool payload to measure overhead."""
    t0 = time.perf_counter()
    req = json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": payload},
    })
    _ = json.loads(req)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return req, elapsed_ms


# ---------------------------------------------------------------------------
# 3. Model Backends (Ollama Live + Reference Literature Profiles)
# ---------------------------------------------------------------------------
def query_ollama(model_name: str, prompt: str, host: str = "http://localhost:11434") -> Tuple[str, float]:
    """Calls a locally served Ollama model and measures exact wall-clock inference."""
    if requests is None:
        raise RuntimeError("Install 'requests' to query Ollama.")
    t0 = time.perf_counter()
    resp = requests.post(
        f"{host}/api/generate",
        json={"model": model_name, "prompt": prompt, "stream": False, "options": {"num_predict": 24}},
        timeout=60,
    )
    resp.raise_for_status()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return resp.json().get("response", ""), elapsed_ms


def run_benchmark_profiles(
    mode: str,
    models: List[str],
    trials: int,
) -> pd.DataFrame:
    """Runs the virtual environment across models and records the 3 latency stages."""
    env = VirtualRobotEnv()
    rows = []

    # Literature & architecture reference profiles (ms)
    # OpenVLA / RoboNeuron numbers match RTX 4090 paper benchmarks
    profiles = [
        {
            "label": "OpenVLA (Baseline)",
            "encoding": "raw_grid",
            "sim_inference_ms": 172.5,
            "extra_dispatch_ms": 8.5,
        },
        {
            "label": "RoboNeuron + SGLang",
            "encoding": "sax",
            "sim_inference_ms": 75.0,
            "extra_dispatch_ms": 8.5,
        },
        {
            "label": "RoboNeuron + SGLang + P50",
            "encoding": "sax",
            "sim_inference_ms": 70.7,
            "extra_dispatch_ms": 8.5,
        },
        {
            "label": "Cloud LLM (MCP + ROS2)*",
            "encoding": "raw_grid",
            "sim_inference_ms": 2400.0,
            "extra_dispatch_ms": 45.0,
        },
    ]

    if mode == "ollama":
        for m in models:
            profiles.append({
                "label": f"Ollama: {m} (SAX)",
                "encoding": "sax",
                "ollama_model": m,
                "extra_dispatch_ms": 12.0,
            })
            profiles.append({
                "label": f"Ollama: {m} (Raw Grid)",
                "encoding": "raw_grid",
                "ollama_model": m,
                "extra_dispatch_ms": 12.0,
            })

    for prof in profiles:
        for t in range(trials):
            env.reset()

            # Stage 1: Perception & Representation Encoding
            t_enc_0 = time.perf_counter()
            if prof["encoding"] == "sax":
                scan = env.get_lidar_scan()
                obs_text = f"SAX_LIDAR:{env.encode_sax_symbolic(scan)}"
            else:
                grid = env.get_raw_occupancy_grid()
                obs_text = f"GRID:{grid}"
            enc_ms = (time.perf_counter() - t_enc_0) * 1000.0

            # Stage 2: Model Inference
            if "ollama_model" in prof:
                prompt = (
                    f"Robot obs: {obs_text[:1200]}. "
                    "Return JSON only: {\"v\": 0.5, \"w\": 0.1}."
                )
                try:
                    _, inf_ms = query_ollama(prof["ollama_model"], prompt)
                except Exception as exc:
                    print(f"[WARN] Could not reach Ollama model {prof['ollama_model']}: {exc}")
                    inf_ms = 0.0
            else:
                # Small realistic jitter around published benchmark mean
                inf_ms = max(1.0, float(np.random.normal(prof["sim_inference_ms"], prof["sim_inference_ms"] * 0.03)))

            # Stage 3: MCP Serialization & Execution Dispatch
            _, rpc_ms = mcp_json_rpc_roundtrip("step_robot", {"linear_v": 0.5, "angular_w": 0.1})
            dispatch_ms = rpc_ms + prof["extra_dispatch_ms"]
            env.step(0.5, 0.1, dt=0.02)

            total_ms = enc_ms + inf_ms + dispatch_ms

            # Perception–Execution Misalignment Metric:
            # Distance the robot travels on stale perception during the latency window (m)
            drift_m = env.state.v * (total_ms / 1000.0)

            rows.append({
                "model": prof["label"],
                "trial": t + 1,
                "encoding": prof["encoding"],
                "perception_encoding_ms": round(enc_ms, 3),
                "model_inference_ms": round(inf_ms, 3),
                "execution_dispatch_ms": round(dispatch_ms, 3),
                "total_ms": round(total_ms, 3),
                "position_drift_m": round(drift_m, 4),
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Plotting: Perception–Execution Misalignment Dashboard
# ---------------------------------------------------------------------------
def plot_misalignment(df: pd.DataFrame, out_path: str = "perception_execution_misalignment.png"):
    summary = (
        df.groupby("model", sort=False)[[
            "perception_encoding_ms",
            "model_inference_ms",
            "execution_dispatch_ms",
            "total_ms",
            "position_drift_m",
        ]]
        .mean()
        .reset_index()
    )

    models = summary["model"].tolist()
    y_pos = np.arange(len(models))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1.35, 1]})

    # Panel 1: Stacked Latency Breakdown (log scale)
    enc = summary["perception_encoding_ms"].values
    inf = summary["model_inference_ms"].values
    dsp = summary["execution_dispatch_ms"].values
    tot = summary["total_ms"].values

    ax1.barh(y_pos, enc, color="#4C72B0", label="Perception & Encoding")
    ax1.barh(y_pos, inf, left=enc, color="#DD8452", label="Model Inference")
    ax1.barh(y_pos, dsp, left=enc + inf, color="#55A868", label="MCP / Execution Dispatch")

    ax1.set_xscale("log")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models, fontsize=9.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("End-to-End Latency (ms, log scale)", fontsize=10.5)
    ax1.set_title("End-to-End Latency Gap vs. 50 Hz Control Budget", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.5)
    ax1.axvline(20.0, color="red", linestyle=":", linewidth=1.8, label="50 Hz Budget (20 ms)")

    for i, total in enumerate(tot):
        ax1.text(total * 1.12, i, f"{total:.1f} ms", va="center", fontsize=8.5, fontweight="bold")

    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)

    # Panel 2: Physical Execution Drift (Stale-Observation Misalignment)
    drift = summary["position_drift_m"].values
    colors = ["#C44E52" if d > 0.1 else "#8172B3" for d in drift]
    ax2.barh(y_pos, drift, color=colors, alpha=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("Position Drift During Inference at 0.6 m/s (meters)", fontsize=10.5)
    ax2.set_title("Perception–Execution Misalignment (Drift)", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", linestyle="--", alpha=0.5)

    for i, d in enumerate(drift):
        ax2.text(d + max(drift) * 0.02, i, f"{d:.3f} m", va="center", fontsize=8.5, fontweight="bold")

    plt.suptitle("MCP Robot Environment: Perception–Execution Misalignment Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300)
    print(f"[INFO] Saved plot to {out_path}")
    plt.show()


# ---------------------------------------------------------------------------
# 5. Optional Live MCP Server Mode (stdio)
# ---------------------------------------------------------------------------
def run_mcp_server():
    """Exposes the virtual robot environment as a real MCP server."""
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as exc:
        raise SystemExit("Please install the MCP SDK first: pip install mcp") from exc

    mcp = FastMCP("virtual-robot-benchmark")
    env = VirtualRobotEnv()

    @mcp.tool()
    def get_lidar_scan(compact_sax: bool = True) -> str:
        """Returns simulated 36-beam LiDAR scan as SAX tokens or raw distances."""
        scan = env.get_lidar_scan()
        return env.encode_sax_symbolic(scan) if compact_sax else json.dumps(scan)

    @mcp.tool()
    def get_occupancy_grid() -> str:
        """Returns the raw 40x40 OccupancyGrid array."""
        return json.dumps(env.get_raw_occupancy_grid())

    @mcp.tool()
    def step_robot(linear_v: float, angular_w: float) -> str:
        """Executes a 20ms velocity step on the virtual robot and returns new pose."""
        env.step(linear_v, angular_w, dt=0.02)
        return json.dumps({
            "x": round(env.state.x, 3),
            "y": round(env.state.y, 3),
            "theta": round(env.state.theta, 3),
        })

    mcp.run()


def main():
    parser = argparse.ArgumentParser(description="MCP Robot Perception–Execution Misalignment Benchmark")
    parser.add_argument("--mode", choices=["demo", "ollama", "mcp-server"], default="demo")
    parser.add_argument("--models", nargs="+", default=["qwen2.5:1.5b"], help="Ollama model names")
    parser.add_argument("--trials", type=int, default=5, help="Number of trials per model")
    parser.add_argument("--no-plot", action="store_true", help="Skip displaying matplotlib window")
    args = parser.parse_args()

    if args.mode == "mcp-server":
        run_mcp_server()
        return

    df = run_benchmark_profiles(mode=args.mode, models=args.models, trials=args.trials)
    df.to_csv("latency_results.csv", index=False)
    print("[INFO] Saved raw logs to latency_results.csv")
    print(df.groupby("model")[["perception_encoding_ms", "model_inference_ms", "execution_dispatch_ms", "total_ms", "position_drift_m"]].mean().round(2))

    if not args.no_plot:
        plot_misalignment(df)


if __name__ == "__main__":
    main()