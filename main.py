import gymnasium as gym
import numpy as np
import math
import time
import random
from train import Trainer
from agent import CustomRewardWrapper
from sim_env import SimGridEnv
try:
    from robot import RealRobotExecutor
except ImportError:
    RealRobotExecutor = None

UPDATE_MODES = ["std", "std_punish", "opposite", "relative", "relative_punish"]    
PUNISH_MODES = ["std_punish", "opposite", "relative_punish"]
REPLAY_MODES = ["none", "prioritized_sweeping", "value_iteration", "backward", "dyna"]
ACTION_MODES = ["epsilon_greedy", "softmax"]

# --------------- CONFIG ---------------
UPDATE_MODE         = UPDATE_MODES[0]
REPLAY_MODE         = REPLAY_MODES[0]
ACTION_SELECT       = ACTION_MODES[1]

TRAINING_EPS        = 95
MAX_EPS_STEPS       = 45

GRID_SHAPE          = (7, 7) # (row, col) from xml robot origin
GRID_ORIGIN         = (0.135, -0.09, 0.03) # in meters, (x, y, z)    
CELL_SIZE           = 0.03 # in meters

FIRST_GOAL_POS      = (6, 1) # (row, col), (0, 0) is bottom right
SECOND_GOAL_POS     = (3, 6) # (row, col), (0, 0) is bottom right
THIRD_GOAL_POS      = (0, 1) # (row, col), (0, 0) is bottom right
GOAL_SEQUENCE       = [SECOND_GOAL_POS, THIRD_GOAL_POS, FIRST_GOAL_POS, SECOND_GOAL_POS]

VIEWER_ENABLED      = True
VIEWER_FREQ         = 10

XML_PATH            = "./model/scene.xml"
OUTDIR              = "./visuals"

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

# --------------- CONFIG ROBOT ---------------
REAL_ROBOT_ENABLED  = True
ROBOT_PORT          = "/dev/ttyACM0"
ROBOT_ID            = "kappa"
REAL_ROBOT_FREQ     = 10
REAL_SAFE_Z         = 0.03
TRAJ_DT             = 0.02
N_INTERP_STEPS      = 20

def make_env(update_mode, goal_sequence=None):
    seq = goal_sequence or GOAL_SEQUENCE
    env = SimGridEnv(
        xml_path=XML_PATH,
        origin_xyz=GRID_ORIGIN,
        grid_shape=GRID_SHAPE,
        cell_size=CELL_SIZE,
        goal_sequence=seq
    )
    env = CustomRewardWrapper(env, update_mode)
    return env

def make_agent(env, update_mode, replay_mode, action_selection):

    real_executor = None
    if REAL_ROBOT_ENABLED:
        if RealRobotExecutor is None:
            raise ImportError("[MAIN]   RealRobotExecutor not found - check real_robot.py")
        
        print("[MAIN]   init real robot")
        real_executor = RealRobotExecutor(
            port=ROBOT_PORT,
            robot_id=ROBOT_ID,
            sim_env=env.unwrapped,
            safe_z=REAL_SAFE_Z,
            traj_dt=TRAJ_DT,
            n_interp_steps=N_INTERP_STEPS,
            max_steps=MAX_EPS_STEPS,
        )
        real_executor.connect()

    def env_factory(row, col):
        return make_env(update_mode, goal_sequence=[(row, col)])
        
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
        q_init=Q_INIT,
        gamma=GAMMA,
        alpha=ALPHA,
        alpha_v=ALPHA_V,
        viewer_enabled=VIEWER_ENABLED,
        viewer_freq=VIEWER_FREQ,
        env_factory=env_factory,
        real_robot_executor=real_executor,
        real_robot_freq=REAL_ROBOT_FREQ
    )

if __name__ == "__main__":

    env = make_env(UPDATE_MODE) 
    
    agent = make_agent(env, UPDATE_MODE, REPLAY_MODE, ACTION_SELECT)

    try:
        agent.training()
    finally:
        # shutting down real robot if crash occurs
        if hasattr(agent, 'real_robot_executor') and agent.real_robot_executor is not None:
            agent.real_robot_executor.disconnect()
