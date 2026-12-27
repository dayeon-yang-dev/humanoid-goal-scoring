# Humanoid Goal Scoring

**HAIC 2026 · Mission 6 · Team 09 · Seoul National University**

A simulated Unitree G1 had to find a randomly placed soccer ball, align for a shot, and score against a moving goalkeeper. Our team combined RGB-D perception, LiDAR localization, a sensor-based walking controller, and a learned kick policy in a ROS 2 / MuJoCo system.

**Team result: 60/64 successful runs (93.75%), with no falls or respawns reported**, in a Mission 6 development evaluation on 16 December 2026. This is the team's reported result using the course simulator and referee, not the final competition score or a real-robot result.

https://github.com/user-attachments/assets/21ee93fd-3430-48bc-8441-9bcf315b66a8


*7.8-second MuJoCo visualization of the team's PPO kick policy at normal speed and in slow motion. This simplified scene illustrates the kick, not the full goalkeeper mission or a recording of the 64-run evaluation.*

## Goal-scoring pipeline

```mermaid
flowchart TB
    S["Estimate ball position and robot pose"] --> A["Move behind the ball and align"]
    A --> R{"Aligned and stable?"}
    R -->|Yes| K["Time the shot and run the PPO kick"]
    R -->|Repeatedly fails checks| P["Fall back to a walking strike or push"]
    K --> V["Check shot outcome"]
    P --> V
    V -->|Retry if recoverable| A

    classDef control fill:#174363,color:#ffffff,stroke:#174363
    class R,K control
```

- **Perception and localization:** Depth is back-projected into the robot frame; floor-relative height, color and geometry distinguish ball candidates. LiDAR scan matching against static walls estimates pose, with gyro and commanded-motion prediction between scans.
- **Approach and alignment:** The controller computes a stand-off pose from the ball estimate and intended shot direction; it approaches without contacting the ball prematurely, then checks the kick's valid input region after stopping.
- **Goalkeeper-aware timing:** A periodic motion model is fitted to observed goalkeeper positions. The controller compares candidate crossing windows before selecting when to execute the kick.
- **Policy integration and recovery:** The team-trained PPO policy takes a 98-dimensional observation and produces 29 joint targets at 50 Hz. A stop–ready–kick–release sequence coordinates handoff between walking and kicking. If a kick cannot be executed or fails, the mission can realign, reacquire the ball, use a walking strike or push, or stop when recovery is not viable.

The walking and kick observation paths use sensor-derived quantities rather than simulator ground-truth pose or ball position. The course referee is separate from the mission's sensor-based completion logic.

## My contributions

I was responsible for integrating Mission 6 and also contributed to integration across the team's missions:

- **Mission 6 integration:** Connecting the ball and robot pose estimates, approach and alignment logic, keeper-aware scheduling, the team's kick executor, and recovery decisions into the mission execution flow.
- **Shared LLM planner:** Developing the local-LLM interface and structured mission-plan validation, including bounded correction attempts. The evaluated model was Qwen3-4B-Instruct-2507, served on the team's infrastructure. The planner converts free-form instructions into mission order and parameters.
- **Sensor-based walking:** Contributing to the controller that reuses the course-provided G1 velocity-policy ONNX with IMU-derived gravity, joint measurements, command and gait-phase observations. The controller arbitrates joint-command ownership with special policies such as kicking and jumping.

I used Claude extensively as a coding assistant during development. The simulation framework and baseline walking policy were supplied by the course; the PPO kick policy was trained by the team, not presented as my individual training work.

## Evaluation

| Evaluation | Team-reported result | Scope |
| --- | --- | --- |
| Mission 6 (16 Dec 2026) | **60/64 (93.75%)**; 0 falls / respawns | Integrated sensor-based-walking version, course simulator and referee |
| PPO kick + T7 handoff | **288/300 (96.0%)** | Offline MuJoCo transition benchmark; no ROS, field or goalkeeper |
| Local LLM planner | **599/600 (99.83%)** exact | 200 generated held-out instructions, each evaluated three times; planner only |

Sources: Team 09's Mission 6 development report (`ab_gtfree_g4`), kick evaluation summary (model_1046 + T7), and 16 December repeated planner evaluation (`qwen3-4b-rep3`). The trial-level Mission 6 records and final competition results are not included in this public portfolio. The figures above are reported development results, not independently reproduced by the examples.

The planner benchmark had one room-scan-direction error. Kick-only success measures successful contact, direction, stability and resumed walking, not goals. All evaluations were in simulation or software; no real-robot deployment was evaluated.

## Runnable examples

These are compact, independently written educational implementations of the underlying ideas, with synthetic observations or scripted model replies. They are **not** extracts of the private competition code, nor a reproduction of the full system.

| Example | What it demonstrates |
| --- | --- |
| [RGB-D geometry](examples/rgbd_geometry.py) | Back-projection, camera-to-robot transformation and height filtering |
| [Kick alignment](examples/kick_alignment.py) | Robust ball estimate, inverse pose geometry and uncertainty-aware envelope check |
| [Keeper window](examples/keeper_window.py) | Period estimation by least squares and launch-window selection |
| [IMU gravity estimation](examples/imu_gravity_estimator.py) | Gyroscope prediction and conditional accelerometer correction |
| [Planner validation](examples/planner_evaluation.py) | Checking a structured reply and retrying after a parameter mismatch |

Run with Python 3.10+ and NumPy:

```bash
python -m pip install -r requirements.txt
python examples/kick_alignment.py
python examples/keeper_window.py
python -m unittest discover -s tests -v
```

The examples require no ROS installation, model weights, GPU, network access, or simulator assets. The deterministic tests check geometry, estimation and validation behavior, not physical scoring.

## Scope and credits

This is a research-oriented portfolio of a course team project. The original course framework, private team implementation, configuration files, trained policy weights and training data are not redistributed here. The examples were prepared with AI assistance and are simplified to make the algorithms inspectable. Project-level performance claims and my individual contributions are intentionally distinguished.
