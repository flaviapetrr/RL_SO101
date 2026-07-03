import time
import numpy as np
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper
from calibration import BilinearCorrection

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
            max_steps: int         = 200,
            calib_path: str        = None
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
            calib_path:      path to a .npz bilinear correction map built by
                             calibrate_workspace.py. if None, true-position
                             reading is disabled (get_true_position raises)
        """
        self.port           = port
        self.robot_id       = robot_id
        self.sim_env        = sim_env
        self.safe_z         = safe_z
        self.traj_dt        = traj_dt
        self.n_interp_steps = n_interp_steps
        self.max_steps      = max_steps

        # loaded lazily in connect() so calib_path can point to a file
        # that doesn't exist yet while just wiring things up
        self.calib_path  = calib_path
        self.calibration = None

        # grid cell we last commanded the arm to -> used as the
        # interpolation query point for the correction map, since the
        # correction is a function of WHERE in the workspace we are
        self._last_commanded_cell = (0, 0)

    def connect(self):
        """
        opens serial connection to pyhsical robot
        turns torque on
        creates a SO101NoGripper instance
        loads the bilinear correction map, if one was provided
        """

        config      = SOFollowerRobotConfig(port=self.port, id=self.robot_id)
        self.robot  = SO101NoGripper(config)
        
        self.robot.connect()
        print("[REAL] robot connected")

        if self.calib_path is not None:
            self.calibration = BilinearCorrection().load(self.calib_path)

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

        # remembered so get_true_position()/get_true_grid_cell() know
        # which workspace region to query the correction map at
        self._last_commanded_cell = (row, col)

        return True

    def get_true_position(self):
        """
        reads the REAL robot's current encoder angles and returns the
        calibration-corrected estimate of the TRUE physical EE position

        read-only: does NOT command any movement, does NOT attempt to
        get the robot any closer to the nominal target - it only tells
        you where the arm actually is right now

        Returns:
            (x, y, z) best estimate of the true EE position, in metres
        Raises:
            RuntimeError if no calibration map was loaded (calib_path=None)
        """

        if self.calibration is None:
            raise RuntimeError(
                "no calibration map loaded - pass calib_path= to "
                "RealRobotExecutor, built via calibrate_workspace.py"
            )

        obs = self.robot.get_observation()
        qpos_rad = {name: np.deg2rad(float(obs[f"{name}.pos"])) for name in MOTOR_NAMES}

        # model's own belief of where it is, from the real encoder angles
        model_xyz = self.sim_env.sim.forward_kinematics(qpos_rad)

        row, col = self._last_commanded_cell
        return self.calibration.correct(row, col, model_xyz)

    def get_true_grid_cell(self):
        """
        converts the calibration-corrected true position into the
        nearest grid cell -> lets training use the cell the arm ACTUALLY
        reached instead of the commanded one, with no corrective movement

        Returns:
            (row, col) nearest grid cell to the true physical position
        """

        x, y, _ = self.get_true_position()
        sim = self.sim_env.sim

        col = round((x - sim.origin_xyz[0]) / sim.cell_size)
        row = round((y - sim.origin_xyz[1]) / sim.cell_size)

        row = int(np.clip(row, 0, sim.rows - 1))
        col = int(np.clip(col, 0, sim.cols - 1))

        return row, col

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

                # diagnostic only, for now: log the calibration-corrected
                # true cell alongside the nominal one, without altering
                # the RL state - see the note in the chat about how to
                # wire this into env.step() itself if you want the
                # discrepancy to actually enter the training signal
                if self.calibration is not None:
                    true_row, true_col = self.get_true_grid_cell()
                    if (true_row, true_col) != (row, col):
                        print(f"           true cell: ({true_row},{true_col}) != commanded ({row},{col})")

            current_state = next_state
            total_reward += reward

        status = "completed" if terminated else "not completed"

        # going back to home pos after the ep is completed
        self.go_to_home()
        print(f"  {status} | tot reward: {total_reward:.2f}")
        print(f"{'='*120}\n")
        return total_reward