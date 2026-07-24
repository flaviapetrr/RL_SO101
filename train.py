import time
import random
import numpy as np
import mujoco.viewer
from agent import QLearningAgent
from replay import BackwardReplay, DynaReplay, PrioritizedSweepingReplay, ValueIterationReplay

class Trainer(QLearningAgent):

    def __init__(
            self,
            *args,
            env_factory             = None,
            real_robot_executor     = None,
            real_robot_freq         = 50,
            **kwargs
            ):

        super().__init__(*args, **kwargs)

        self.env_factory            = env_factory
        self.real_robot_executor    = real_robot_executor        
        self.real_robot_freq        = real_robot_freq
        # plot savings
        self.q_snapshots            = {}
        self.punishment_count       = 0
        self.max_goal_phase         = 0
        self.known_hits             = []
        self.all_trajectories       = []
        self.all_replays            = []
        self.fk_mismatches          = []
        self.q_table_history        = []

    def _get_q_grid(self, current_phase):
        """
        extracts q_table
        """
        env_u = self.env.unwrapped
        q_grid = []
        for r in range(env_u.rows):
            for c in range(env_u.cols):
                s = (r * env_u.cols + c) * env_u.n_goals + current_phase
                val = np.max(self.q_table[s]) if self.update_mode in ["std", "std_punish", "relative"] else np.min(self.q_table[s])
                q_grid.append(val)
        return q_grid
    
    def _decode_state(self, state):
        """
        translates state 1D position into (r, c) coords
        """
        env_u = self.env.unwrapped
        grid_pos = state // env_u.n_goals
        row = grid_pos // env_u.cols
        col = grid_pos % env_u.cols
        return row, col
    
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
                self.env.unwrapped.viewer = viewer
            except Exception as e:
                print(f"[TRAIN]    error in starting viewer: {e}")
                self.viewer_enabled = False

        try:
            for ep in range(self.training_eps):

                render_this_ep = self.viewer_enabled and (ep % self.viewer_freq == 0)

                # reset
                current_state, _ = self.env.reset()

                episode_path = [current_state]
                replay_batches = []
                hit_punishment = False
                start_phase = self.env.unwrapped.goal_phase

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
                    next_state, reward, terminated, truncated, info = self.env.step(action)

                    if info and "fk_mismatch" in info:
                        self.fk_mismatches.append((ep, step, current_state, next_state, action, info["nominal"], info["actual"]))
                    
                    self.all_trajectories.append((ep, step, current_state, next_state, action, reward))

                    episode_path.append(next_state)

                    if info.get("msg") == "joint_error":
                        hit_punishment = True
                        self.known_hits.append((ep, step, current_state, next_state, action, reward))

                    if render_this_ep and viewer is not None:
                        viewer.sync()
                        time.sleep(0.015)
                    
                    # computing TD error aka surprise for prioritized sweeping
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

                    
                    # if there is memory -> save the step
                    if self.replay_mode != "none":
                        self.buffer.store_step(current_state, action, next_state, reward, terminated)
                    
                    # if p_s also adding to priority queue
                    if self.replay_mode == "prioritized_sweeping":
                        self.buffer.push(td_error, current_state, action)

                    current_state = next_state
                    total_reward += reward
            
                    env_u = self.env.unwrapped
                    rows, cols, n_goals = env_u.rows, env_u.cols, env_u.n_goals
                        
                    current_phase = min(env_u.goal_phase, n_goals - 1)
                    
                    q_grid = []
                    for r in range(rows):
                        for c in range(cols):
                            s = (r * cols + c) * n_goals + current_phase
                            if self.update_mode in ["std", "std_punish", "relative"]:
                                val = np.max(self.q_table[s])
                            else:
                                val = np.min(self.q_table[s])
                            q_grid.append(val)

                    self.q_table_history.append((ep, step, f"Q{current_phase + 1}", q_grid))

                if self.replay_mode != "none":
                    print("[TRAIN]  performing replays")
                    window = []
                    current_batch = []

                    if self.replay_mode == "prioritized_sweeping":
                        for _ in range(self.convergence_max):
                            if self.buffer.is_empty():
                                break
                                
                            p_state, p_action = self.buffer.pop()
                            p_next_state, p_reward, p_terminated = self.buffer.model[(p_state, p_action)]
                            
                            delta = self.q_table_update(p_state, p_action, p_next_state, p_reward, p_terminated)
                        
                            current_batch.append((p_state, p_next_state, p_action, p_reward))

                            # backpropagation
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
                                
                                current_batch.append((d_state, d_next_state, d_action, d_reward))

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
                                
                                current_batch.append((b_state, b_next_state, b_action, b_reward))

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

                                current_batch.append((v_state, v_next_state, v_action, v_reward))

                                window.append(delta)
                                if len(window) > self.convergence_n: window.pop(0)
                                if len(window) == self.convergence_n and sum(window) < self.convergence_eps: break

                    if current_batch:
                        replay_batches.append(current_batch)
            
                self.q_table_history.append((ep, "End", "Post-Replay", self._get_q_grid(current_phase)))

                recent_hits = list(set([ns for e, step, s, ns, a, r in self.known_hits if e > ep - 10]))

                # reach goal snapshot
                while start_phase < self.env.unwrapped.goal_phase:
                    found_goal = start_phase + 1
                    self.max_goal_phase = max(self.max_goal_phase, found_goal)
                    snap_name = f"Found G{found_goal}"
                    
                    if snap_name not in self.q_snapshots:
                        self.q_snapshots[snap_name] = (ep + 1, np.copy(self.q_table), found_goal, replay_batches, list(episode_path), recent_hits)
                    
                    start_phase += 1

                # hit snapshots (max 3)
                if hit_punishment and self.punishment_count < 3:
                    snap_name = f"Hit #{self.punishment_count + 1}"
                    self.q_snapshots[snap_name] = (ep + 1, np.copy(self.q_table), self.env.unwrapped.goal_phase, replay_batches, list(episode_path), recent_hits)
                    self.punishment_count += 1

                # final snapshot
                if ep == self.training_eps - 1:
                    self.q_snapshots["End Training"] = (ep + 1, np.copy(self.q_table), self.max_goal_phase, replay_batches, list(episode_path), recent_hits)

                if replay_batches:
                    self.all_replays.append((ep, list(replay_batches)))

                reach_goal = terminated
                self.ep_reach_goal.append(1 if reach_goal else 0)

                if reach_goal:
                    self.goal_count += 1

                #if (ep + 1) % 10 == 0:
                if True:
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

    def save_csv_logs(self, outdir, real_robot):
        import os
        import csv
        
        os.makedirs(outdir, exist_ok=True)
        print(f"[TRAIN] saving CSVs into folder: {outdir}")

        # parameters
        with open(f"{outdir}/parameters.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value"])
            
            params = {
                "update_mode": self.update_mode,
                "replay_mode": self.replay_mode,
                "action_selection": self.action_selection,
                "training_eps": self.training_eps,
                "max_episode_steps": self.max_episode_steps,
                "std_step_val": getattr(self.env.unwrapped, 'std_step_val', 'N/A'),
                "gamma": self.gamma,
                "alpha": self.alpha
            }
            
            if self.action_selection == "epsilon_greedy":
                params["epsilon_start"] = self.epsilon_start
                params["epsilon_min"] = self.epsilon_min
                params["decay_rate"] = self.decay_rate
            elif self.action_selection == "softmax":
                params["beta"] = self.beta
                
            if self.replay_mode != "none":
                params["convergence_n"] = self.convergence_n
                params["convergence_eps"] = self.convergence_eps
                params["convergence_max"] = self.convergence_max
                
                if self.replay_mode == "prioritized_sweeping":
                    params["theta"] = self.theta

            if real_robot:
                params["error_threshold_deg"] = getattr(self.env.unwrapped, 'error_threshold_deg', 'N/A')
            
            # 4. Scrittura su file
            for key, val in params.items():
                writer.writerow([key, val])

        # q_table
        env_u = self.env.unwrapped
        with open(f"{outdir}/q_tables_history.csv", "w", newline="") as f:
            writer = csv.writer(f)
            header = ["Episode", "Step", "Active_Q"] + [f"R{r}_C{c}" for r in range(env_u.rows) for c in range(env_u.cols)]
            writer.writerow(header)
            for ep, step, phase_name, q_grid in self.q_table_history:
                writer.writerow([ep, step, phase_name] + q_grid)

        # trajs
        with open(f"{outdir}/trajectories.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "Step", "State_ID", "State_Row", "State_Col", "Next_State_ID", "Next_State_Row", "Next_State_Col", "Action", "Reward"])
            for ep, step, s, ns, a, r in self.all_trajectories:
                sr, sc = self._decode_state(s)
                nsr, nsc = self._decode_state(ns)
                writer.writerow([ep, step, s, sr, sc, ns, nsr, nsc, a, r])

        # replays
        with open(f"{outdir}/replays.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Episode", "State_ID", "State_Row", "State_Col", "Next_State_ID", "Next_State_Row", "Next_State_Col", "Action", "Reward"])
            for ep, batches in self.all_replays:
                for b_idx, batch in enumerate(batches): 
                    for s, ns, a, r in batch:
                        sr, sc = self._decode_state(s)
                        nsr, nsc = self._decode_state(ns)
                        writer.writerow([ep, s, sr, sc, ns, nsr, nsc, a, r])

        if real_robot:
            # hits
            with open(f"{outdir}/hits.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Episode", "Step", "State_ID", "State_Row", "State_Col", "Next_State_ID", "Next_State_Row", "Next_State_Col", "Action", "Reward"])
                for ep, step, s, ns, a, r in self.known_hits:
                    sr, sc = self._decode_state(s)
                    nsr, nsc = self._decode_state(ns)
                    writer.writerow([ep, step, s, sr, sc, ns, nsr, nsc, a, r])

            # FK mismatches
            with open(f"{outdir}/fk_mismatches.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Episode", "Step", "State_ID", "State_Row", "State_Col", "Next_State_ID", "Next_State_Row", "Next_State_Col", "Action", "Nominal_Row", "Nominal_Col", "Actual_Row", "Actual_Col"])
                for ep, step, s, ns, a, nom, act in self.fk_mismatches:
                    sr, sc = self._decode_state(s)
                    nsr, nsc = self._decode_state(ns)
                    writer.writerow([ep, step, s, sr, sc, ns, nsr, nsc, a, nom[0], nom[1], act[0], act[1]])
                
        print("[TRAIN] saving completed")