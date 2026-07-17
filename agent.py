import gymnasium as gym
import numpy as np

UPDATE_MODES = ["std", "std_punish", "opposite", "relative", "relative_punish"]    
REPLAY_MODES = ["none", "prioritized_sweeping", "value_iteration", "backward", "dyna"]

class QLearningAgent():

    def __init__(
            self,
            env,
            update_mode: str            = "std",
            replay_mode: str            = "none",
            action_selection: str       = "epsilon_greedy",
            training_eps: int           = 400,
            max_episode_steps: int      = 100,
            epsilon_start: float        = 1.0,
            epsilon_min: float          = 0.01,
            decay_rate: float           = 0.99,
            beta: float                 = 100,
            theta: float                = 0.0001,
            q_init: float               = 0.0,
            gamma: float                = 0.99,
            alpha: float                = 0.1,
            alpha_v: float              = 0.1,
            convergence_n: int          = 10, # moving window
            convergence_eps: float      = 0.001, # convergence threshold
            convergence_max: int        = 150, # max nr replay
            viewer_enabled: bool        = False,
            viewer_freq: int            = 10
            ):  
        
        if update_mode not in UPDATE_MODES:
            raise ValueError(f"Error: '{update_mode}' not valid.\nValid options: {UPDATE_MODES}")
        
        if replay_mode not in REPLAY_MODES:
            raise ValueError(f"Error: '{replay_mode}' not valid.\nValid options: {REPLAY_MODES}")
        
        self.env                    = env
        self.update_mode            = update_mode
        self.replay_mode            = replay_mode
        self.action_selection       = action_selection
        self.training_eps           = training_eps
        self.max_episode_steps      = max_episode_steps
        self.epsilon                = epsilon_start
        self.epsilon_start          = epsilon_start
        self.epsilon_min            = epsilon_min
        self.decay_rate             = decay_rate
        self.beta                   = beta
        self.theta                  = theta
        self.q_init                 = q_init
        self.gamma                  = gamma
        self.alpha                  = alpha
        self.alpha_v                = alpha_v
        self.convergence_n          = convergence_n
        self.convergence_eps        = convergence_eps
        self.convergence_max        = convergence_max
        self.viewer_enabled         = viewer_enabled
        self.viewer_freq            = viewer_freq
        self.state_space            = env.observation_space.n
        self.action_space           = env.action_space.n
        self.q_table                = np.full((self.state_space, self.action_space), self.q_init)
        self.v_table                = np.zeros(self.state_space)

        self.ep_reach_goal          = [] # list to track reaching goals
        self.goal_count             = 0 # goal reaching counter

    def q_table_update(self, state, action, next_state, reward, terminated):
        """
        Update equation, depends on mode:
            1. std && std_punish:   classical one-step bellman equation
            2. opposite:            punishment based one-step bellman equation
            3. relative:            contextual update equation
            4. relative_punish:     contextual update equation for punishment values
        """
        # saving q_table before any update
        old_q = self.q_table[state][action]

        if terminated:
            optimal_next = 0.0
        elif self.update_mode in ["opposite", "relative_punish"]:
            optimal_next = np.min(self.q_table[next_state])
        else:
            optimal_next = np.max(self.q_table[next_state])

        if self.update_mode in ["std", "std_punish", "opposite"]:
            self.q_table[state][action] += self.alpha * (
            reward + self.gamma * optimal_next - self.q_table[state][action])
        # "relative", "relative_punish"
        else:
            # r_v = (r_chosen + sum(stored value of all unchosen states)) / nr.space
            # first getting possible actions
            sum_unchosen_q = sum(self.q_table[state][a] for a in range(self.action_space) if a != action)
            r_v = (reward + sum_unchosen_q) / (self.action_space)
                    
            # update V first
            # V(s) = V(s) + alpha * (r_v - V(s))
            self.v_table[state] += self.alpha_v * (r_v - self.v_table[state])
            
            self.q_table[state][action] += self.alpha * (
                reward - self.v_table[state] + self.gamma * optimal_next - self.q_table[state][action]
            )

        # returns difference between new q-val and old one
        return abs(self.q_table[state][action] - old_q)

    def epsilon_greedy(self, epsilon, state):
        """epsilon-greedy action selection policy"""
        if np.random.random() > epsilon:
            q_vals = self.q_table[state]
            return np.random.choice(np.flatnonzero(q_vals == q_vals.max()))
        else:
            return np.random.randint(len(self.q_table[state]))
        
    def epsilon_decay(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.decay_rate)
        return self.epsilon
        
    def softmax(self, beta, state):
        """softmax action selection policy with Gibbs distribution"""
        
        q_vals = self.q_table[state]

        # taking max q-val to then subtract it
        # trick to ensure numeric stability, avoiding huge nrs
        max_q = np.max(q_vals)

        # computing softmax
        exp_q = np.exp((q_vals - max_q) * beta)
        prob = exp_q / np.sum(exp_q)

        # returns selected action
        return np.random.choice(len(q_vals), p=prob)
    
class CustomRewardWrapper(gym.RewardWrapper):
    def __init__(self, env, update_mode):
        super().__init__(env)
        self.update_mode = update_mode

    def reward(self, reward):
        if self.update_mode in ["std_punish", "opposite", "relative_punish"]:
            if reward > 0:
                return -reward
        return reward
    
    def __getattr__(self, name):
        return getattr(self.env, name)