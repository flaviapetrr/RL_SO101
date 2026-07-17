"""
real_env.py
============
Ambiente di training interamente sul robot reale.

Non viene MAI usato per simulare la dinamica come fonte di verità - la
"cella corrente" che il training vede è sempre quella letta dal robot
reale via FK, discretizzata sulla cella più vicina, non quella nominale
che è stata comandata.

"Ostacolo dinamico" (errore di tracciamento sui primi 3 giunti):
    Durante l'interpolazione verso una cella, ad ogni micro-step si
    controlla l'errore reale-vs-comandato SOLO sui primi 3 giunti nella
    catena cinematica (shoulder_pan, shoulder_lift, elbow_flex - quelli
    che reggono il peso del braccio e sono più esposti a urti/blocchi).
    Se l'errore supera ERROR_THRESHOLD_DEG:
        1. il movimento si ferma IMMEDIATAMENTE (nessun altro comando inviato)
        2. si legge la posizione vera raggiunta fin lì (FK sugli encoder)
        3. lo stato del training viene aggiornato a quella cella vera
        4. quello step riceve reward = -1

    La penalità è "one-shot": non viene salvato nessun flag persistente,
    quindi lo step successivo (anche nello stesso episodio) riparte
    completamente pulito, senza alcun effetto residuo.
"""

import time
import numpy as np
from env import GridEnv
from sim_physics import SO101Physics, MOTOR_NAMES, HOME_DEG

# isolating first 3 joints -> where the deg threshold is being checked
MONITORED_JOINTS = MOTOR_NAMES[:3]

class RealGridEnv(GridEnv):
    """
    extension of GridEnv for RL training antirely on real robot
    
    uses SO101Physiscs only as an offline IK - FK solver

    implements joints deg tracking for collision/hit detection
    """

    def __init__(
            self,
            xml_path,
            origin_xyz,
            grid_shape,
            cell_size,
            real_robot,
            goal_sequence                    = None,
            start_pos                        = (3, 3),
            safe_z: float                    = 0.05,
            n_interp_steps: int              = 30,
            traj_dt: float                   = 0.03,
            error_threshold_deg: float       = 6.0,
            settle_time: float               = 0.15,
            ):

        super().__init__(
            grid_shape=grid_shape,
            goal_sequence=goal_sequence,
            start_pos=start_pos
            )

        if real_robot is None:
            raise ValueError("[RENV] no connected robot detected - check main.py")

        # initializing SO101Physics -> physics simulator
        self.kinematics = SO101Physics(xml_path, origin_xyz, grid_shape, cell_size)

        self.origin_xyz             = origin_xyz
        self.cell_size              = cell_size
        self.safe_z                 = safe_z
        self.n_interp_steps         = n_interp_steps
        self.traj_dt                = traj_dt
        self.error_threshold_deg    = error_threshold_deg
        self.settle_time            = settle_time
        self.robot                  = real_robot

    @property
    def physics(self):
        """
        exposes the dm_control.Physics object as a direct attribute
        train.py accesses it via self.env.unwrapped.physics
        this property makes that work without exposing SO101Physics internals

        gives only last kinematic position, it does not represent a real-time synch
        NOT USED -> could be helpful for parallel sim / real training
        """
        return self.kinematics.physics

    def _sync_kinematics_with_robot(self):
        """
        reads encoders of real motors to map the actual position into the sim world
        """
        obs = self.robot.get_observation()
        for name in MOTOR_NAMES:
            self.kinematics.physics.named.data.qpos[name] = np.deg2rad(float(obs[f"{name}.pos"]))

        self.kinematics.physics.forward()

    def _compute_target_deg(self, row, col):
        """
        computes IK from real motor position
        """
        self._sync_kinematics_with_robot()
        return self.kinematics.get_ik_target_qpos(row, col, z_override=self.safe_z)

    def _true_position_and_cell(self):
        """
        reads encoder and uses get_cell_from_qpos for FK + cell position
        """
        obs = self.robot.get_observation()
        qpos_deg = {name: float(obs[f"{name}.pos"]) for name in MOTOR_NAMES}
        row, col = self.kinematics.get_cell_from_qpos(qpos_deg)
        return row, col

    def _interpolate_to(self, target_deg, monitor_first_joints=False, custom_steps=None):
        """
        interpolation from current pos to target pos

        hit detection:
            if monitor_first_joints=True, check error on MONITORED_JOINTS:
                if error > error_threshold_deg -> mov interrupted and back to True
                if mov completed -> False
        """
        obs = self.robot.get_observation()
        current = {name: float(obs[f"{name}.pos"]) for name in MOTOR_NAMES}

        steps = custom_steps if custom_steps is not None else self.n_interp_steps

        for i in range(1, steps + 1):
            alpha = i / steps
            action = {}
            action_deg = {}
            for name in MOTOR_NAMES:
                val = current[name] + alpha * (target_deg[name] - current[name])
                action[f"{name}.pos"] = val
                action_deg[name] = val

            self.robot.send_action(action)
            time.sleep(self.traj_dt)

            if monitor_first_joints:
                obs_now = self.robot.get_observation()
                for name in MONITORED_JOINTS:
                    actual = float(obs_now[f"{name}.pos"])
                    error = abs(actual - action_deg[name])
                    if error > self.error_threshold_deg:
                        print(f"[RENV]  over threshold on {name}: "
                              f"target {action_deg[name]:.1f}° real {actual:.1f}° "
                              f"error {error:.1f}° -> interrupted")
                        return True  # interrupted

        return False  # completed

    def _go_to_home(self):
        """
        reinitializes robot at the beginning of every episode
        """
        self._interpolate_to(HOME_DEG, monitor_first_joints=False, custom_steps=50)

    def _move_to_cell(self, row, col, monitor=False, custom_steps=None):
        """
        Pattern unificato "IK -> interpola -> rileggi la cella vera",
        usato sia da reset() sia da step() - evita di scrivere due volte
        la stessa sequenza con il rischio che una delle due copie non
        rilegga mai la posizione vera dopo il movimento.

        Args:
            row, col: cella nominale target
            monitor:  se True, applica il controllo urto sui primi 3
                     giunti durante l'interpolazione (usato in step());
                     se False, movimento "silenzioso" senza soglia
                     (usato per andare a home/cella di partenza in reset())

        Returns:
            (true_row, true_col, interrupted, ik_failed)
                true_row, true_col: cella vera raggiunta (via FK), o
                                     (None, None) se la IK è fallita
                interrupted:         True se il movimento si è fermato
                                      per errore soglia (solo se monitor=True)
                ik_failed:           True se la IK non ha trovato soluzione
        """
        target_deg = self._compute_target_deg(row, col)
        if target_deg is None:
            return None, None, False, True

        interrupted = self._interpolate_to(target_deg, monitor_first_joints=monitor, custom_steps=custom_steps)

        if not interrupted:
            time.sleep(self.settle_time)

        true_row, true_col = self._true_position_and_cell()
        return true_row, true_col, interrupted, False

    # ---------------------------------------------------------------
    # gym interface
    # ---------------------------------------------------------------
    def reset(self, seed=None, options=None):
        # Inizializza fase e posizione nominale (es. 3,3) dal parent
        super().reset(seed=seed, options=options)

        print("[RENV]   going to home pos")
        self._go_to_home()
        time.sleep(self.settle_time * 2)

        print("[RENV]   going to starting cell")
        nominal_row, nominal_col = divmod(self.grid_pos, self.cols)
        true_row, true_col, _interrupted, ik_failed = self._move_to_cell(nominal_row, nominal_col, monitor=False, custom_steps=50)

        if ik_failed:
            print("[RENV]   error - IK failed during reset")
        else:
            # Mai fidarsi del comando: la posizione di partenza è quella
            # VERA letta dagli encoder, non quella nominale assunta ciecamente
            if (true_row, true_col) != (nominal_row, nominal_col):
                print(f"[RENV]   cella di partenza vera ({true_row},{true_col}) "
                      f"diversa da quella nominale ({nominal_row},{nominal_col})")
            self.grid_pos = true_row * self.cols + true_col
            self.current_state = self._encode(self.grid_pos, self.goal_phase)

        return self.current_state, {}

    def step(self, action):
        """
        Flow:
            1. stesso controllo "muro" di GridEnv - nessun movimento
               fisico se la mossa uscirebbe dalla griglia
            2. IK per la cella nominale successiva
            3. movimento fisico con monitoraggio dei primi 3 giunti
            4a. se interrotto da errore soglia -> legge la cella vera
                raggiunta fin lì, aggiorna lo stato, reward = -1
                (one-shot, nessuna persistenza)
            4b. se completato -> legge comunque la cella vera raggiunta
                (può differire dalla nominale) e applica la logica di
                goal standard SULLA CELLA VERA, non su quella comandata
        """
        current_row, current_col = divmod(self.grid_pos, self.cols)
        delta_row, delta_col = self.action_map[action]
        next_row, next_col = current_row + delta_row, current_col + delta_col

        # muro: nessun movimento fisico, comportamento identico a GridEnv
        if not (0 <= next_row < self.rows and 0 <= next_col < self.cols):
            return self.current_state, 0.0, False, False, {"msg": "wall"}

        true_row, true_col, interrupted, ik_failed = self._move_to_cell(next_row, next_col, monitor=True)
        if ik_failed:
            return self.current_state, 0.0, True, False, {"msg": "IK failed"}
        self.grid_pos = true_row * self.cols + true_col

        if interrupted:
            # penalità one-shot: nessun flag salvato, il prossimo step
            # riparte identico a uno step normale
            self.current_state = self._encode(self.grid_pos, self.goal_phase)
            return self.current_state, -1.0, False, False, {"msg": "joint_error"}

        info_dict = {}
        if (true_row, true_col) != (next_row, next_col):
            info_dict["fk_mismatch"] = True
            info_dict["nominal"] = (next_row, next_col)
            info_dict["actual"] = (true_row, true_col)

        # nessuna interruzione -> logica di goal standard, sulla cella VERA
        goal_row, goal_col = self.goal_sequence[self.goal_phase]
        reached_goal = (true_row == goal_row and true_col == goal_col)

        if reached_goal:
            self.goal_phase += 1
            is_last_goal = (self.goal_phase == self.n_goals)
            self.current_state = self._encode(self.grid_pos, min(self.goal_phase, self.n_goals - 1))
            if is_last_goal:
                return self.current_state, 1.0, True, False, {"msg": "completed"}
            else:
                return self.current_state, 1.0, False, False, {"msg": f"reached goal {self.goal_phase}"}

        self.current_state = self._encode(self.grid_pos, self.goal_phase)
        return self.current_state, 0.0, False, False, {}