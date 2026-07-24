import gymnasium as gym
from env import GridEnv
from sim_physics import SO101Physics

class SimGridEnv(GridEnv):
    """
    extension of GridEnv calss by adding MuJoCo physics simulation backend

    sychronizes the physical MuJoCo state thanks to the SO101Physics backend

    combines the logical RL updates (GridEnv) and the IK (SO101Pyhisics) to update the simulation
    """

    def __init__(
            self,
            xml_path,
            origin_xyz, 
            grid_shape,
            cell_size,
            goal_sequence                    = None,
            start_pos                        = (3, 3),
            std_step_val: float              = -0.3
            ):

        # initializing RL logic -> state space, action space, goal seq, etc
        super().__init__(
            grid_shape=grid_shape,
            goal_sequence=goal_sequence,
            start_pos=start_pos,
            std_step_val=std_step_val
            )
        
        # initializing physics simulator -> load XML, visual grid, prepare MuJoCo phyisics obj
        self.sim = SO101Physics(xml_path, origin_xyz, grid_shape, cell_size)

    @property
    def physics(self):
        """
        exposes the dm_control.Physics object as a direct attribute
        train.py accesses it via self.env.unwrapped.physics
        this property makes that work without exposing SO101Physics internals
        """
        return self.sim.physics
    
    def reset(self, seed=None, options=None):
        """
        resets both the physics simulation and the RL environment

        order matters:
            sim resets first -> back to homing position
            then GridEnv resets the agent position and goal phase
        """
        # resetting MuJoCo -> all joints back to home pos
        self.sim.reset()

        if hasattr(self, 'viewer') and self.viewer is not None:
            self.viewer.sync()
            import time
            time.sleep(1.0)

        # resetting RL state -> getting stating pos and resetting goal_phase
        result = super().reset(seed=seed, options=options)

        # moving arm to home pos
        start_row, start_col = divmod(self.grid_pos, self.cols)
        if not self.sim.move_to(start_row, start_col):
            print(f"[SIM]    warning - IK failed moving to starting cell ({start_row},{start_col}) during reset")

        return result

    def step(self, action):
        """
        runs one step of the RL loop and moves the virtual robot arm
        extends GridEnv logic by adding kinematic execution
 
        Flow:
            GridEnv.step() handles all RL logic (state, reward, termination)
            and checks if the agent hit a wall -> skip the physics move
            
            if not:
            SO101Physics.move_to() handles the IK solution and movement
            
        Args:
            action: integer 0-7 (one of the 8 directions)
 
        Returns:
            (state, reward, terminated, truncated, info)
        """

        # running RL -> updating grid_pos, goal_phase, current_state, reward
        state, reward, terminated, truncated, info = super().step(action)

        # hit wall -> agent stayed in place -> no physical movement, no IK solver called
        if info.get("msg") == "wall":
            return state, reward, terminated, truncated, info

        # converting updated grid_pos into (row, col) coords for IK solver
        row, col = divmod(self.grid_pos, self.cols)

        # asking SO101Physics to run IK and move the virtual arm to (row, col)
        # if IK fails -> terminate ep
       
        if not self.sim.move_to(row, col):
            return self.current_state, 0, True, False, {"msg": "IK failed"}

        return state, reward, terminated, truncated, info