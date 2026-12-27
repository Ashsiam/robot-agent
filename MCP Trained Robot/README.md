# MCP Robot Environment: Perception–Execution Misalignment Benchmark

A lightweight, reproducible benchmark for measuring and visualizing the **perception–execution latency gap** (and resulting physical drift) across Embodied AI backends—comparing **local VLAs**, **optimized serving layers (RoboNeuron + SGLang)**, **cloud LLM MCP architectures**, and **local Ollama LLMs** against a real-time **50 Hz (20 ms)** robot control loop.

---

## 1. Overview & Motivation

Modern LLM- and VLA-driven robots face a fundamental **frequency mismatch**: low-level controllers (ROS2 / Ackermann chassis) expect continuous commands at **50 Hz (20 ms/step)**, while reasoning models take tens of milliseconds to several seconds per step.

This benchmark isolates the three stages of the embodied AI loop:
1. **Perception & Encoding (`perception_encoding_ms`)** — Sensor capture and representation overhead (e.g., raw `40×40` `OccupancyGrid` vs. compact SAX symbolic LiDAR tokens).
2. **Model Inference (`model_inference_ms`)** — Core LLM/VLA forward pass (local Ollama inference or published RTX 4090 literature baselines).
3. **MCP / Execution Dispatch (`execution_dispatch_ms`)** — JSON-RPC serialization, bridge overhead, and kinematic step execution.

From total end-to-end latency, it computes **Perception–Execution Misalignment (Drift)**: how far the robot physically travels on stale observations while waiting for the model to respond (at nominal `0.6 m/s` cruise speed).

---

## 2. Repository Structure

```text
.
├── mcp_latency_benchmark.py             # Virtual 2D robot, MCP server, benchmark runner & plotter
├── setup_guide.md                       # Step-by-step venv, pip, and Ollama setup instructions
├── requirements.txt                     # Python dependencies
├── results/
│   ├── latency_results.csv              # Per-trial raw timing & drift logs
│   └── perception_execution_misalignment.png  # Two-panel latency & drift figure
├── .gitignore
└── README.md
```

---

## 3. Quick Start

### Prerequisites
- Python 3.10+
- *(Optional)* [Ollama](https://ollama.com) installed locally if benchmarking live local LLMs.

### Setup Virtual Environment

**Linux / macOS**
```bash
python3 -m venv mcp_robot_venv
source mcp_robot_venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell)**
```powershell
python -m venv mcp_robot_venv
.\mcp_robot_venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 4. Usage

### Option A: Run Demo Mode (Literature Baselines + Local Virtual Robot)
Runs without any API keys or local LLM server:
```bash
python mcp_latency_benchmark.py --mode demo --trials 5
```

### Option B: Benchmark Live Local Ollama Models
First pull one or more models:
```bash
ollama pull qwen2.5:1.5b
ollama pull llama3.2:3b
```
Then run the benchmark comparing **SAX symbolic encoding** vs. **raw OccupancyGrid**:
```bash
python mcp_latency_benchmark.py --mode ollama --models qwen2.5:1.5b llama3.2:3b --trials 5
```

### Option C: Run as a Standalone MCP Server
Expose `get_lidar_scan`, `get_occupancy_grid`, and `step_robot` over `stdio` to any MCP-compatible client (e.g., Claude Desktop, Cursor, or a custom agent):
```bash
python mcp_latency_benchmark.py --mode mcp-server
```

*(Pass `--no-plot` in headless/SSH environments to skip opening the Matplotlib GUI window.)*

---

## 5. Results

After running Option A or B, the script outputs:
- `latency_results.csv` — Per-trial breakdown containing:
  `model`, `trial`, `encoding`, `perception_encoding_ms`, `model_inference_ms`, `execution_dispatch_ms`, `total_ms`, `position_drift_m`.
- `perception_execution_misalignment.png` — Two-panel visualization:
  1. **End-to-End Latency Breakdown (log scale)** vs. the **50 Hz (20 ms)** control budget.
  2. **Physical Execution Drift (meters)** during the inference stall window.

### Sample Visualization
![Perception–Execution Misalignment](results/perception_execution_misalignment.png)

### Key Baseline References
| Model / Architecture | Encoding | Mean Inference Latency | Notes |
| :--- | :--- | :---: | :--- |
| **OpenVLA (Baseline)** | Raw Grid | ~172.5 ms | RTX 4090 paper baseline |
| **RoboNeuron + SGLang** | SAX | ~75.0 ms | Optimized serving engine |
| **RoboNeuron + SGLang + P50** | SAX | ~70.7 ms | + 50% FastV visual token pruning |
| **Cloud LLM (MCP + ROS2)\*** | Raw Grid | ~2400.0 ms | Illustrative HTTP/MCP round-trip delay |

*\*Illustrative reference profile representing cloud-to-local MCP round-trip overhead.*

---

## 6. Reproducibility & Hardware Notes

When recording new results in `results/`, document your machine specs so latency numbers are comparable:
- **CPU / GPU / VRAM:** *(e.g., RTX 4090 / Jetson Nano / Apple M2)*
- **OS & Python version:** *(e.g., Ubuntu 22.04, Python 3.11)*
- **Trials per model:** *(default: `5`)*

---

## 7. References
- **RoboNeuron** — OpenVLA / SGLang / FastV latency baselines
- **Spatial and Semantic Reasoning via MCP (2026)** — OccupancyGrid vs. SAX symbolic representation overhead
- **ROSBag MCP Server (Fu et al., 2025)** — Deterministic ROS2 MCP tool offloading & bridge latency
- **Agentic LLM-Driven HRI** — Cloud-to-local HTTP/REST latency in closed-loop control
- **Large Language Models for Robotics** — 50 Hz (20 ms) control frequency mismatch & dual-system architectures
