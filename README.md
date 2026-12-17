# Robot Agent

A small AI agent that controls a simulated robot. You type a task, a local language model chooses a tool, and the robot moves in a 2D room.

## Features

- Runs a local model through [Ollama](https://ollama.com) (default: `qwen3:4b`)
- 2D simulation with [IR-SIM](https://github.com/hanruihua/ir-sim)
- Live position and heading in the simulation window
- Code-level check that refuses moves ending within 30 cm of an obstacle ahead

## Files

| File | Purpose |
|---|---|
| `agent.py` | Tools, instructions for the model and the agent loop |
| `robot.py` | Robot movement and sensors in the simulator |
| `world.yaml` | The room, obstacles and robot starting position |

## Setup

Install Python and Ollama, then run:

```bash
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # macOS / Linux
pip install ir-sim ollama
ollama pull qwen3:4b
python agent.py
```

To use another model, pull it and change `MODEL` in `agent.py`.

## Example tasks

- `Move forward until you are blocked`
- `Turn left 90 degrees, then move forward for 1 second`
- `What is in front of you?`

Type `q` to quit.

## Tools available to the model

| Tool | Description |
|---|---|
| `get_distance` | Distance to the nearest object in the path, in cm |
| `move_forward` | Speed up to 1, duration up to 2 seconds |
| `rotate` | Positive angle turns left, negative turns right |
| `capture_image` | Simulated camera description |
| `stop` | Stops the robot |

## Limitations

- Simulation only; no real hardware support yet
- The camera is simulated and does not recognise objects
- The safety check only looks straight ahead and is not sufficient for a real robot
