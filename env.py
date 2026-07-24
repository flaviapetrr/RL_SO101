import gymnasium as gym
import numpy as np

class GridEnv(gym.Env):
    """
    extension of a gym environment to implement a 2D planar and discrete grid env (MDP)

    handles the logic of a MDP

    creates an augmented state to handle the request of reaching multiple goals sequentially
    during the same training session: augmented_state = grid_pos * self.n_goals + phase

    performs discrete action and returns the outcome
    """
    
    def __init__(
            self, 
            grid_shape: np.ndarray              = np.array([7, 7]), 
            goal_sequence                       = None,
            start_pos                           = (3, 3),
            std_step_val: float                 = -0.3
            ):
        
        super().__init__()

        self.rows               = grid_shape[0]
        self.cols               = grid_shape[1]
        self.n_cells            = self.rows * self.cols # total nr of cells
        self.goal_sequence      = list(goal_sequence) if goal_sequence is not None else [(0, 0)]
        self.start_pos          = start_pos
        self.std_step_val       = std_step_val
        self.n_goals            = len(self.goal_sequence)
        self.n_states           = self.n_cells * self.n_goals # augmented state space
        self.grid_pos           = 0  # pos on grid in self.n_cells
        self.goal_phase         = 0  # what goal following now
        self.current_state      = 0  # augmented state
        self.observation_space  = gym.spaces.Discrete(self.n_states)
        self.action_space       = gym.spaces.Discrete(8)
        self.action_map         = {
                                    0: (-1,  0), # up
                                    1: (-1,  1), # up-dx
                                    2: ( 0,  1), # dx
                                    3: ( 1,  1), # down-dx
                                    4: ( 1,  0), # dx
                                    5: ( 1, -1), # down-sx
                                    6: ( 0, -1), # sx
                                    7: (-1, -1), # up-sx
                                }
        
        if isinstance(self.start_pos, str):
            if self.start_pos != "random":
                raise ValueError(f"Error: '{self.start_pos}' not valid.\nValid options: 'random' or tuple (r, c)")
        else:
            if not isinstance(self.start_pos, (tuple, list, np.ndarray)) or len(self.start_pos) != 2:
                raise ValueError(f"Error: '{self.start_pos}' not valid.\nValid options: 'random' or tuple (r, c)")
 
            start_r, start_c = self.start_pos
            if not (0 <= start_r < self.rows and 0 <= start_c < self.cols):
                raise ValueError(
                    f"Error: start_pos {self.start_pos} is out of bounds for grid shape: {grid_shape},\nValid limits: rows: [0 - {self.rows - 1}], col: [0 - {self.cols - 1}]."
                )


        
    def _encode(self, grid_pos, phase):
        """
        converts 2D space (grid_pos, phase) in 1D integer number
        in the augmented state space -> Q-table indexing
        """
        return grid_pos * self.n_goals + phase

    def reset(self, seed=None, options=None):
        """
        resets initial state at the beginning of every episode

        -> handles random starting position
        """
        super().reset(seed=seed)
        if isinstance(self.start_pos, str) and self.start_pos == "random":
            # choosing random cell inside grid
            start_r = int(np.random.randint(0, self.rows))
            start_c = int(np.random.randint(0, self.cols))
            grid_start = (start_r, start_c)
        else:
            # using given starting pos
            grid_start = self.start_pos

        # setting current state and position
        self.grid_pos = (grid_start[0] * self.cols) + grid_start[1]
        self.goal_phase = 0
        # getting the augmented initial state to pass to the agent
        self.current_state  = self._encode(self.grid_pos, self.goal_phase)

        return self.current_state, {}

    def step(self, action):
        """
        applies one discrete actions and returns outcome

        Returns: 
            (next_state, reward, terminated, truncated, info)

        Reward structure:
            1.0  reached a goal (intermediate or final)
            0.0  normal step or wall hit
        """

        # converts flat grid_pos into 2D coords (row, col)
        current_row, current_col = divmod(self.grid_pos, self.cols)
        # looking at the deltas to apply to current_pos for the selected action
        delta_row, delta_col = self.action_map[action]

        # computing possible next_pos
        next_row, next_col = current_row + delta_row, current_col + delta_col
        
        # POS CHECKS
        # checking if wall hit
        # if going outside the grid stay in the current position, no reward, continue ep
        if not (0 <= next_row < self.rows and 0 <= next_col < self.cols):
            return self.current_state, self.std_step_val, False, False, {"msg": "wall"}

        # valid move -> updating current grid_pos
        self.grid_pos = next_row * self.cols + next_col

        # reading which goal is being followed
        goal_row, goal_col = self.goal_sequence[self.goal_phase]
        # checking if reached current goal
        reached_goal = (next_row == goal_row and next_col == goal_col)
        
        if reached_goal:
            # advancing to next goal phase
            self.goal_phase += 1
            # checking if reachd last goal
            is_last_goal = (self.goal_phase == self.n_goals)
            # encoding new state
            self.current_state = self._encode(self.grid_pos, 
                                              min(self.goal_phase, self.n_goals - 1))
            
            # if last goal is reached -> reward, end episode
            if is_last_goal:
                return self.current_state, 1.0, True, False, {"msg": "completed"}
            # if intermediate goal - > reward, continue ep
            else:
                return self.current_state, 1.0, False, False, {"msg": f"reached goal {self.goal_phase}"}
        
        # if no goal reached aka normal step -> updating state, no reward, continue ep
        self.current_state = self._encode(self.grid_pos, self.goal_phase)
        
        return self.current_state, self.std_step_val, False, False, {}