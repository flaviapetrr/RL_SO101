# RL_SO101: Reinforcement Learning on a Simulated and Real-World LeRobot SO-101

This repository contains an applied Reinforcement Learning project focused on testing tabular Q-Learning agents on the SO-101 robot arm, both in a MuJoCo simulated environment and on the physical robot.
The agent learns to trace a sequential trajectory (e.g. a triangle) across a discrete grid by visiting an ordered list of goal cells.

Building upon previous work, this project acts as a practical extension of the core Q-Learning framework, bridging the gap between theoretical algorithm design and physical sim-to-real deployment.

## Core Algorithms

The learning foundation of this repository uses the same algorithmic base developed in my core Q-Learning project.
See **[internship](https://github.com/flaviapetrr/internship/tree/main/QLearning)** for the full theoretical breakdownof each method. Only a brief summary is given here.

The agent is model-free and value-based, with several configurable components:

1. **Update rules**: standard reward-maximising Q-Learning, punishment-minimising variants, and contextual/relative update rules.
2. **Experience replay & planning**: Backward Replay, Dyna, Prioritized Sweeping, and Value Iteration, inspired by biological hippocampal replays.
3. **Action selection**: epsilon-greedy or softmax.

## Repository Structure

This repository is about applying those algorithms to a real robotic arm, handling the grid environment, the MuJoCo physics backend, and the real-robot execution loop.

- **`agent.py`** — `QLearningAgent` class: Q-table updates, action selection (epsilon-greedy / softmax), and `CustomRewardWrapper` for punishment-based update modes.
- **`replay.py`** — replay buffer implementations: `BackwardReplay`, `DynaReplay`, `PrioritizedSweepingReplay`, `ValueIterationReplay`.
- **`env.py`** — `GridEnv`: pure RL logic for the discrete grid world. Uses an augmented state space (`cell × goal_phase`) so the agent can distinguish which goal in the sequence it is currently chasing.
- **`sim_physics.py`** — `SO101Physics`: MuJoCo/dm_control backend. Generates the visual grid in the scene XML and runs Inverse Kinematics to move the simulated arm.
- **`sim_env.py`** — `SimGridEnv`: connects `GridEnv` (RL logic) with `SO101Physics` (simulation), so every RL step also moves the simulated arm.
- **`robot.py`** — `RealRobotExecutor`: drives the physical robot. Periodically runs a full episode on the real hardware using the policy learned so far in simulation, executing the same `env.step()` logic and mirroring it physically.
- **`so101_nogripper.py`** — `SO101NoGripper`: thin wrapper around LeRobot's `SOFollower` that excludes the gripper motor (physically disconnected on this unit).
- **`train.py`** — `Trainer`: main training loop, including replay scheduling, MuJoCo viewer integration, and periodic real-robot evaluation episodes.
- **`main.py`** — entry point: configuration (grid shape, goal sequence, hyperparameters, real robot settings) and training launch.
- **`model/`** — MuJoCo scene XML and STL meshes for the SO-101 arm.

## Sim-to-Real Approach

Training a tabular agent directly on physical hardware is impractical, this project follows a standard sim-to-real pattern:

1. The agent trains entirely in MuJoCo simulation, where each episode takes milliseconds.
2. Every `REAL_ROBOT_FREQ` simulated episodes, the episode is executed once on the physical robot (`RealRobotExecutor.run_real_episode`), so learning progress can be observed directly on hardware without waiting for full convergence.
3. Inverse Kinematics is solved once in simulation using the **[DeepMind Control Suite (dm_control)](https://github.com/google-deepmind/dm_control)** physics bindings (`SO101Physics.move_to`).
   The resulting joint targets are then sent to the real robot as position-actuator commands, interpolated smoothly over several intermediate steps to avoid abrupt motion.

## Hardware Assembly and Setup

To successfully deploy the learned policies to the physical world, the real SO-101 robot arm must be properly assembled, wired, and calibrated using the LeRobot framework. 

For detailed step-by-step instructions on how to physically build and configure the robot you can refer to these guides:
- by **[SeeedStudio](https://wiki.seeedstudio.com/lerobot_so100m/)**
- by **[HuggingFace](https://huggingface.co/docs/lerobot/en/so101)**

## Prerequisites

- Python 3.x
- `gymnasium`, `numpy`, `dm_control`, `mujoco`
- `lerobot` (for `SOFollower` / physical robot communication)
- A connected SO-101 robot arm (only required for real-robot execution)

## Usage

1. Clone the repository:
    ```bash
    git clone https://github.com/flaviapetrr/RL_SO101.git
    cd RL_SO101
    ```
2. Configure the grid, goal sequence, and hyperparameters in `main.py`. Set `REAL_ROBOT_ENABLED = False` to train in simulation only.
3. Run training:
    ```bash
    python main.py
    ```

## References

The theoretical foundation of the algorithms used here is detailed in **[internship](https://github.com/flaviapetrr/internship/tree/main/QLearning)**, and relies on the following literature:

- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction*. MIT Press.
- Palminteri, S., et al. (2015). Contextual modulation of value signals in reward and punishment learning. *Nature Communications*, 6(1), 8096.
- Mattar, M. G., & Daw, N. D. (2018). Prioritized memory access explains planning and hippocampal replay. *Nature Neuroscience*, 21(11), 1609-1617.
- Cazé, R., et al. (2018). Hippocampal replays under the scrutiny of reinforcement learning models. *Journal of Neurophysiology*, 120(6), 2877-2896.
