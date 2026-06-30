import gymnasium as gym
from env import GridEnv
from sim_physics import SO101Physics

class SimGridEnv(GridEnv):
    """
    Extension of GridEnv calss by adding MuJoCo physics simulation backend

    Every time the RL class moves the agent in a new cell,
    this class moves the virtual robot arm to the same cell in simulation
    """

    def __init__(self, xml_path, origin_xyz, grid_shape, cell_size, goal_sequence=None):
        """
        Initialises:
            RL environment      -> GridEnv
            physics simulator   -> SO101Physics
 
        Args:
            xml_path:      path to the MuJoCo scene XML
            origin_xyz:    real-world (x,y,z) of grid cell (0,0) in metres
            grid_shape:    (rows, cols) of the grid
            cell_size:     size of each cell in metres
            goal_sequence: list of (row,col) goal positions passed to GridEnv
        """

        # initializing RL logic -> state stape, action space, goal seq, etc
        super().__init__(grid_shape=grid_shape, goal_sequence=goal_sequence)
        # initializing physics simulator -> load XML, visual grid, prepare MuJoCo phyisics obj
        self.sim = SO101Physics(xml_path, origin_xyz, grid_shape, cell_size)

    @property
    def physics(self):
        """
        exposes the dm_control Physics object as a direct attribute
        train.py accesses it via self.env.unwrapped.physics —
        this property makes that work without exposing SO101Physics internals.
        """

        return self.sim.physics
    
    def reset(self, seed=None, options=None):
        """
        resets both the physics simulation and the RL environment

        Order matters: 
            sim resets first
            then GridEnv resets the agent position and goal phase
        """
        # resetting MuJoCo -> all joints back to default positions
        self.sim.reset()
        # resetting RL state
        return super().reset(seed=seed, options=options)

    def step(self, action):
        """
        runs one step of the RL loop and moves the virtual robot arm
 
        Flow:
            GridEnv.step() handles all RL logic (state, reward, termination)
            Check:
                if the agent hit a wall -> skip the physics move
                else move the arm in the simulator via IK to the new cell
 
        Args:
            action: integer 0-7 (one of the 8 directions)
 
        Returns:
            (state, reward, terminated, truncated, info)
        """

        # running RL -> updating grid_pos, goal_phase, current_state
        state, reward, terminated, truncated, info = super().step(action)

        # hit wall -> agent stayed in place -> no physical movement
        if info.get("msg") == "wall":
            return state, reward, terminated, truncated, info

        # converting updated grid_pos into (row, col) coords for IK solver
        row, col = divmod(self.grid_pos, self.cols)

        # asking SO101Physics to run IK and move the virtual arm to (row, col)
        # if IK fails -> terminate ep
       
        if not self.sim.move_to(row, col):
            return self.current_state, 0, True, False, {"msg": "IK failed"}

        return state, reward, terminated, truncated, info