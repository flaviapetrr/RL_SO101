import time
import random
import numpy as np
import mujoco.viewer
from agent import QLearningAgent
from replay import BackwardReplay, DynaReplay, PrioritizedSweepingReplay, ValueIterationReplay

class Trainer(QLearningAgent):

    def __init__(self, *args, env_factory=None, real_robot_executor=None, real_robot_freq=50, **kwargs):
        super().__init__(*args, **kwargs)
        self.env_factory = env_factory
        self.real_robot_executor = real_robot_executor        
        self.real_robot_freq = real_robot_freq

    def training(self):
        """
        Train agent
        
        Available update_modes:
            std
            relative
            std_punish
            opposite
            relative_punish
        
        Available replay modes:
            (none)
            backward
            prioritized_sweeping
            value_iteration
            dyna

        Available action selection modes:
            epsilon-greedy
            softmax
        """

        selection_note = f"  tau: {(1/self.beta):.3f} beta: {self.beta}" if self.action_selection == "softmax" else ""
        print("="*120)
        print(" "*40, "TRAINING\n"
              f"ep: {self.training_eps}  |  update: {self.update_mode}  |  replay: {self.replay_mode}  |    action: {self.action_selection}{selection_note}")
        print("="*120)

        # initializing buffer
        if self.replay_mode == "backward":
            self.buffer = BackwardReplay()
        elif self.replay_mode == "dyna":
            self.buffer = DynaReplay()
        elif self.replay_mode == "prioritized_sweeping":
            self.buffer = PrioritizedSweepingReplay(theta=self.theta)
        elif self.replay_mode == "value_iteration":
            self.buffer = ValueIterationReplay()

        viewer = None
        if self.viewer_enabled:
            try:
                viewer = mujoco.viewer.launch_passive(self.env.unwrapped.physics.model.ptr, 
                                                      self.env.unwrapped.physics.data.ptr)
            except Exception as e:
                print(f"[TRAIN] error in starting viewer: {e}")
                self.viewer_enabled = False
        try:
            for ep in range(self.training_eps):

                render_this_ep = self.viewer_enabled and (ep % self.viewer_freq == 0)

                # reset
                current_state, _ = self.env.reset()

                if render_this_ep and viewer is not None:
                    viewer.sync()

                step = 0
                truncated = terminated = False
                total_reward = 0
                
                # computing epsilon for the current episode
                if self.action_selection == "epsilon_greedy":
                    self.epsilon = self.epsilon_decay()

                if self.replay_mode == "backward":
                    self.buffer.clear()
                
                for step in range(self.max_episode_steps):
                    if terminated or truncated:
                        break
                    
                    # selecting action
                    if self.action_selection == "epsilon_greedy":
                        action = self.epsilon_greedy(self.epsilon, current_state)
                    elif self.action_selection == "softmax":
                        action = self.softmax(self.beta, current_state)

                    # performing selected action on the env
                    next_state, reward, terminated, truncated, _ = self.env.step(action)
                    
                    if render_this_ep and viewer is not None:
                        viewer.sync()
                        time.sleep(0.015)
                    
                    #computing TD error aka surprise for prioritized sweeping
                    if self.replay_mode == "prioritized_sweeping":
                        if self.update_mode in ["opposite", "relative_punish"]:
                            optimal_next = np.min(self.q_table[next_state])
                        else:
                            optimal_next = np.max(self.q_table[next_state])

                        if terminated:
                            optimal_next = 0.0

                        target = reward + self.gamma * optimal_next
                        td_error = abs(target - self.q_table[current_state][action])

                    # updating q_table
                    self.q_table_update(current_state, action, next_state, reward, terminated)

                    # if there is memoryy -> save the step
                    if self.replay_mode != "none":
                        self.buffer.store_step(current_state, action, next_state, reward, terminated)
                    
                    # if p_s also adding to priority queue
                    if self.replay_mode == "prioritized_sweeping":
                        self.buffer.push(td_error, current_state, action)

                    current_state = next_state
                    total_reward += reward
            
                if self.replay_mode != "none":

                    window = []

                    if self.replay_mode == "prioritized_sweeping":
                        for _ in range(self.convergence_max):
                            if self.buffer.is_empty():
                                break
                                
                            p_state, p_action = self.buffer.pop()
                            p_next_state, p_reward, p_terminated = self.buffer.model[(p_state, p_action)]
                            
                            delta = self.q_table_update(p_state, p_action, p_next_state, p_reward, p_terminated)
                        
                            # Backpropagation
                            for pred_state, pred_action, pred_reward, pred_terminated in self.buffer.predecessors[p_state]:
                                if pred_terminated: pred_opt_next = 0.0
                                elif self.update_mode in ["opposite", "relative_punish"]: pred_opt_next = np.min(self.q_table[p_state])
                                else: pred_opt_next = np.max(self.q_table[p_state])
                                    
                                pred_target = pred_reward + self.gamma * pred_opt_next
                                pred_error = abs(pred_target - self.q_table[pred_state][pred_action])
                                self.buffer.push(pred_error, pred_state, pred_action)
                            
                            window.append(delta)
                            if len(window) > self.convergence_n: window.pop(0)
                            if len(window) == self.convergence_n and sum(window) < self.convergence_eps: break
                                
                    elif self.replay_mode == "dyna":
                        if self.buffer.size() > 0:
                            for _ in range(self.convergence_max):
                                d_state, d_action, d_next_state, d_reward, d_terminated = self.buffer.random_sample()
                                
                                delta = self.q_table_update(d_state, d_action, d_next_state, d_reward, d_terminated)
                                
                                window.append(delta)
                                if len(window) > self.convergence_n: window.pop(0)
                                if len(window) == self.convergence_n and sum(window) < self.convergence_eps: break

                    elif self.replay_mode == "backward":
                        backward_trajectory = list(self.buffer.backward_traj(len(self.buffer.episode_history)))
                        traj_len = len(backward_trajectory)
                        
                        if traj_len > 0:
                            for i in range(self.convergence_max):
                                b_state, b_action, b_next_state, b_reward, b_terminated = backward_trajectory[i % traj_len]
                                
                                delta = self.q_table_update(b_state, b_action, b_next_state, b_reward, b_terminated)
                                
                                window.append(delta)
                                if len(window) > self.convergence_n: window.pop(0)
                                if len(window) == self.convergence_n and sum(window) < self.convergence_eps: break

                    elif self.replay_mode == "value_iteration":
                        known_transitions = [
                            (s, a, ns, r, term) for (s, a), (ns, r, term) in self.buffer.model.items()
                        ]

                        if known_transitions:
                            for _ in range(self.convergence_max):
                                v_state, v_action, v_next_state, v_reward, v_terminated = random.choice(known_transitions)
                                
                                delta = self.q_table_update(v_state, v_action, v_next_state, v_reward, v_terminated)
                                                                
                                window.append(delta)
                                if len(window) > self.convergence_n: window.pop(0)
                                if len(window) == self.convergence_n and sum(window) < self.convergence_eps: break

                reach_goal = terminated
                self.ep_reach_goal.append(1 if reach_goal else 0)

                if reach_goal:
                    self.goal_count += 1

                if (ep + 1) % 10 == 0:
                    status = "completed" if terminated else "not completed"
                    success_rate = (sum(self.ep_reach_goal[-10:]) / 10) * 100
                    decay_note = f" | epsilon: {self.epsilon:.3f}" if self.action_selection == "epsilon_greedy" else ""
                    print(f"ep {ep+1:4} | finished traj so far: {self.goal_count:3} | success (last 10 ep): {success_rate:3.0f}% | "
                          f"tot reward: {total_reward:6.2f} | traj: {status}{decay_note}")

                if (self.real_robot_executor is not None and (ep + 1) % self.real_robot_freq == 0):
                    self.real_robot_executor.run_real_episode(agent=self, env=self.env, episode_nr=ep+1)
                    
        finally:
            if viewer is not None:
                viewer.close()

        print("="*120)
        print(" "*40, "TRAINING COMPLETE")
        print("="*120)