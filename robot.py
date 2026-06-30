import time
import numpy as np
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper

MOTOR_NAMES  = ["shoulder_pan",
                "shoulder_lift",
                "elbow_flex",
                "wrist_flex",
                "wrist_roll"
                ]

class RealRobotExecutor:
    """
    handles physical robot execution during a real episode
    called by Trainer every REAL_ROBOT_FREQ simulated ep
    """
    def __init__(
            self,
            port,
            robot_id,
            sim_env,
            safe_z: float          = 0.07,
            traj_dt: float         = 0.02,
            n_interp_steps: int    = 20,
            max_steps: int         = 200
            ):
        """
        Args:
            port:            serial port the robot is connected to
            robot_id:        robot identifier string
            sim_env:         SimGridEnv instance -> to read IK results and grid params
            safe_z:          height above the table in metres for real robot movements
            traj_dt:         pause in seconds between each interpolated microstep
            n_interp_steps:  number of intermediate commands sent per cell move
            max_steps:       maximum steps allowed in one real episode before stopping
        """
        self.port           = port
        self.robot_id       = robot_id
        self.sim_env        = sim_env
        self.safe_z         = safe_z
        self.traj_dt        = traj_dt
        self.n_interp_steps = n_interp_steps
        self.max_steps      = max_steps

    def connect(self):
        """
        opens serial connection to pyhsical robot
        turns torque on
        creates a SO101NoGripper instance
        """

        config      = SOFollowerRobotConfig(port=self.port, id=self.robot_id)
        self.robot  = SO101NoGripper(config)
        
        self.robot.connect()
        print("[REAL] robot connected")

    def disconnect(self):
        """safely disconnects robot -> turns torques off"""

        if self.robot:
            self.robot.disconnect()
            print("[REAL] robot disconnected")

    def _interpolate_to(self, target_qpos_deg):
        """
        sends n_interp_steps commands from the robot current pose to target_qpos_deg
        target_qpos_deg: dict {motor_name: degrees}
        """
        obs = self.robot.get_observation()
        current = {name: float(obs[f"{name}.pos"]) for name in MOTOR_NAMES}

        for i in range(1, self.n_interp_steps + 1):
            alpha  = i / self.n_interp_steps
            action = {}
            for name in MOTOR_NAMES:
                action[f"{name}.pos"] = current[name] + alpha * (target_qpos_deg[name] - current[name])
            self.robot.send_action(action)
            time.sleep(self.traj_dt)
            
    def go_to_home(self):
        """moves robot to predefined home position"""

        self._interpolate_to({
            "shoulder_pan": 0.0,
            "shoulder_lift": 0.0,
            "elbow_flex": 0.0,
            "wrist_flex": 90.0,
            "wrist_roll": 0.0
            })

    def _move_to_cell(self, row, col):
        """
        moves physical robot arm to grid cell (row, col) smoothly
 
        Flow:
            1. asks simulator to compute IK for (row, col) at safe_z height
               -> simulator updates its internal qpos with the IK solution
            2. reads target qpos from the simulator
            3. reads current qpos from the physical robot
            4. sends n_interp_steps intermediate commands interpolating between them
 
        Args:
            row, col: grid coordinates of the target cell
 
        Returns:
            True if movement completed successfully, False if IK failed
        """

        # running IK solver in the simulator
        success = self.sim_env.sim.move_to(row, col, z_override=self.safe_z)
        if not success:
            return False

        # reading joint angles just computed by dm_control IK solver
        physics = self.sim_env.physics
        target = {}

        for name in MOTOR_NAMES:
            rad = float(physics.named.data.qpos[name][0])
            target[name] = float(np.rad2deg(rad))

        self._interpolate_to(target)

        return True

    def run_real_episode(self, agent, env, episode_nr):
        """
        runs one complete episode on the physical robot using the current policy
        called by Trainer every REAL_ROBOT_FREQ simulated ep
        uses env.step() for all state logic
        physical robot mirrors every step the agent takes in the simulated env
 
        Flow x step:
            1. selects action using policy (greedy if epsilon_greedy, else softmax)
            2. env.step() updates the logical state (grid_pos, goal_phase, reward)
            3. if not a wall: _move_to_cell() physically moves the robot arm
            4. repeats until terminated, truncated, or max_steps reached
 
        Args:
            agent:      QLearningAgent -> used for action selection and policy type
            env:        Gym env -> CustomRewardWrapper wrapping SimGridEnv
            episode_nr: which simulation episode triggered this real run (log purposes)
 
        Returns:
            total_reward accumulated during the episode
        """

        print(f"\n{'='*120}")
        print(" "*40, f"REAL EPISODE (after simulated ep: {episode_nr})")
        print(f"{'='*120}")

        # bringing robot to home_pos
        self.go_to_home()
        time.sleep(1)

        # reset env
        current_state, _ = env.reset()
        terminated = truncated = False
        total_reward = 0.0

        for step in range(self.max_steps):
            if terminated or truncated:
                break

            # selection action choosing current policy
            if agent.action_selection == "epsilon_greedy":
                action = agent.epsilon_greedy(agent.epsilon, current_state)
            else:
                action = agent.softmax(agent.beta, current_state)

            # RL logic handled by env.step()
            next_state, reward, terminated, truncated, info = env.step(action)

            # reading grid_pos that env just moved to
            row, col = divmod(env.unwrapped.grid_pos, env.unwrapped.cols)
            msg = info.get("msg", "")

            print(f"  step {step+1}: state {current_state} -> {next_state} | reward = {reward:.2f}"
                  + (f" [{msg}]" if msg else ""))

            # moving only if not hit wall
            if msg != "wall":
                if not self._move_to_cell(row, col):
                    print("[ROBOT]  IK failed - truncated")
                    break

            current_state = next_state
            total_reward += reward

        status = "completed" if terminated else "not completed"

        # going back to home pos after the ep is completed
        self.go_to_home()
        print(f"  {status} | tot reward: {total_reward:.2f}")
        print(f"{'='*120}\n")
        return total_reward