import math
from train import Trainer
from agent import CustomRewardWrapper
from env import GridEnv
from sim_env import SimGridEnv
from real_env import RealGridEnv
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper

REAL_ROBOT_TRAINING = False

UPDATE_MODES = ["std", "std_punish", "opposite", "relative", "relative_punish"]    
PUNISH_MODES = ["std_punish", "opposite", "relative_punish"]
REPLAY_MODES = ["none", "prioritized_sweeping", "value_iteration", "backward", "dyna"]
ACTION_MODES = ["epsilon_greedy", "softmax"]

# --------------- CONFIG ---------------
UPDATE_MODE         = UPDATE_MODES[0]
REPLAY_MODE         = REPLAY_MODES[1]
ACTION_SELECT       = ACTION_MODES[1]

TRAINING_EPS        = 65
MAX_EPS_STEPS       = 45
STD_STEP_VAL        = -0.3

GRID_SHAPE          = (7, 7) # (row, col) from xml robot origin
GRID_ORIGIN         = (0.135, -0.09, 0.03) # meters, (x, y, z)    
CELL_SIZE           = 0.03 # meters
START_POS           = (3, 3) # "random" or (r, c)

FIRST_GOAL_POS      = (6, 1) # (row, col), (0, 0) is bottom right
SECOND_GOAL_POS     = (3, 6) # (row, col), (0, 0) is bottom right
THIRD_GOAL_POS      = (0, 1) # (row, col), (0, 0) is bottom right
GOAL_SEQUENCE      = [SECOND_GOAL_POS, THIRD_GOAL_POS, FIRST_GOAL_POS, SECOND_GOAL_POS]

OBS_THRESHOLD        = 6.0 # deg - threshold checked on the first three joints (only on real)

XML_PATH            = "./model/scene.xml"
OUTDIR              = "./tests"

# --------------- PARAMS ---------------

# epsilon greedy
EPSILON_START       = 1.0
EPSILON_MIN         = 0.05
DECAY_RATE          = math.exp(math.log(EPSILON_MIN / EPSILON_START) / (TRAINING_EPS * 0.8)) # epsilon decay factor
# softmax   
BETA                = 60 # 1/temperature

Q_INIT              = 0.0
GAMMA               = 0.95 # discount factor
ALPHA               = 0.3 # learning rate
ALPHA_V             = 0.3    
THETA               = 0.001 # treshold for ps

# --------------- CONFIG SIM --------------- 
VIEWER_ENABLED      = False # forced to False if REAL_ROBOT_TRAINING = True
VIEWER_FREQ         = 10

# --------------- CONFIG ROBOT ---------------
ROBOT_PORT           = "/dev/ttyACM0"
ROBOT_ID             = "kappa"
REAL_SAFE_Z          = 0.05
N_INTERP_STEPS       = 10
TRAJ_DT              = 0.03
SETTLE_TIME          = 0.15  # pause after each movement before reading the position

def make_env(update_mode, real_robot=None, goal_sequence=None):
    seq = goal_sequence or GOAL_SEQUENCE
    
    if REAL_ROBOT_TRAINING:
        print("[MAIN]   init real env")
        env = RealGridEnv(
            xml_path=XML_PATH,
            origin_xyz=GRID_ORIGIN,
            grid_shape=GRID_SHAPE,
            cell_size=CELL_SIZE,
            real_robot=real_robot,
            goal_sequence=seq,
            start_pos=START_POS,
            std_step_val=STD_STEP_VAL,
            safe_z=REAL_SAFE_Z,
            n_interp_steps=N_INTERP_STEPS,
            traj_dt=TRAJ_DT,
            error_threshold_deg=OBS_THRESHOLD,
            settle_time=SETTLE_TIME,
        )
    else:
        print("[MAIN]   init sim env")
        env = SimGridEnv(
            xml_path=XML_PATH,
            origin_xyz=GRID_ORIGIN,
            grid_shape=GRID_SHAPE,
            cell_size=CELL_SIZE,
            goal_sequence=seq,
            start_pos=START_POS,
            std_step_val=STD_STEP_VAL
        )
 
    env = CustomRewardWrapper(env, update_mode)
    return env


def make_agent(env, update_mode, replay_mode, action_selection):
    def env_factory(row, col):
        # used by replays
        return CustomRewardWrapper(GridEnv(grid_shape=GRID_SHAPE, goal_sequence=[(row, col)], std_step_val=STD_STEP_VAL), update_mode)
        
    viewer_enabled = VIEWER_ENABLED and not REAL_ROBOT_TRAINING
    
    return Trainer(
        env,
        update_mode=update_mode,
        replay_mode=replay_mode,
        action_selection=action_selection,
        training_eps=TRAINING_EPS,
        max_episode_steps=MAX_EPS_STEPS,
        epsilon_start=EPSILON_START,
        epsilon_min=EPSILON_MIN,
        decay_rate=DECAY_RATE,
        beta=BETA,
        theta=THETA,
        q_init=Q_INIT,
        gamma=GAMMA,
        alpha=ALPHA,
        alpha_v=ALPHA_V,
        viewer_enabled=viewer_enabled,
        viewer_freq=VIEWER_FREQ,
        env_factory=env_factory,
        real_robot_freq=9999999   # useless
    )

if __name__ == "__main__":
    real_robot = None
    
    if REAL_ROBOT_TRAINING:
        print("[MAIN]   connecting to real robot")
        config = SOFollowerRobotConfig(port=ROBOT_PORT, id=ROBOT_ID)
        real_robot = SO101NoGripper(config)
        real_robot.connect()
        print("[MAIN]   ready")

    try:
        import os
        from datetime import datetime
        
        TEST = "real "if REAL_ROBOT_TRAINING else "sim"
        # creating folder
        timestamp = datetime.now().strftime("%d%m%Y_%H%M%S")
        test_dir = f"{OUTDIR}/{timestamp}_{UPDATE_MODE}_{REPLAY_MODE}_{TEST}"
        os.makedirs(test_dir, exist_ok=True)

        env = make_env(UPDATE_MODE, real_robot=real_robot) 
        agent = make_agent(env, UPDATE_MODE, REPLAY_MODE, ACTION_SELECT)
        
        agent.training()
        
        import plot
        plot.plot_qvalue_snapshots(agent, f"{test_dir}/snapshots_q.png")
        plot.plot_replay_trajectories(agent, f"{test_dir}/replay_trajs.png")
        
        agent.save_csv_logs(test_dir, REAL_ROBOT_TRAINING)

    finally:
        if real_robot is not None:
            print("[MAIN]   taking robot to home pos")
            try:
                env.unwrapped._go_to_home()
                import time
                time.sleep(1)
            except Exception as e:
                print(f"[MAIN]  error in going to home pos: {e}")

            print("[MAIN]   disconnected from real robot")
            real_robot.disconnect()