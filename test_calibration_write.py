"""
test_active_calibration.py
==========================
Verifica la calibrazione ATTIVA. 
Invece di leggere e basta, pre-compensa il target calcolato per annullare
l'errore meccanico, forzando il robot ad andare fisicamente sulla cella esatta.

Logica:
    1. Calcola il target nominale (dove fisicamente deve andare)
    2. Legge l'offset [dx, dy, dz] dalla mappa di calibrazione
    3. Sottrae l'offset: target_ik = nominale - offset
    4. Manda il robot al target_ik
    5. Legge la posizione per verificare che l'errore sia ~0
"""

import time
import numpy as np
from dm_control.utils import inverse_kinematics

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper
from sim_env import SimGridEnv
from calibration import BilinearCorrection

# ─────────────────────────────────────────────────────────────────────────────
SAFE_Z      = 0.05    
TRAJ_STEP_M = 0.005
TRAJ_DT     = 0.02
CALIB_PATH  = "calib_map.npz"

GRID_SHAPE  = (7, 7)
GRID_ORIGIN = (0.135, -0.09, 0.03) # Deve matchare quello di calibrazione e training
CELL_SIZE   = 0.03
XML_PATH    = "./model/scene.xml"

ROBOT_PORT  = "/dev/ttyACM0"
ROBOT_ID    = "kappa"

MOTOR_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]

# Punti misti per testare sia la calibrazione pura che l'interpolazione
TEST_WAYPOINTS = [
    (0, 0), (0, 3), (0, 6), # Edge alto
    (3, 0), (3, 3), (3, 6), # Centro
    (6, 0), (6, 3), (6, 6), # Edge basso
    (1, 1), (5, 5), (2, 4)  # Punti off-grid (mai calibrati)
]

# ─────────────────────────────────────────────────────────────────────────────
def plan_safe_trajectory(physics, start_pos, target_pos):
    dist = np.linalg.norm(target_pos - start_pos)
    if dist < 1e-4:
        return []

    n_steps = max(1, int(np.ceil(dist / TRAJ_STEP_M)))
    cartesian_waypoints = [start_pos + (i / n_steps) * (target_pos - start_pos) for i in range(1, n_steps + 1)]

    qpos_trajectory = []
    for wp in cartesian_waypoints:
        ik_result = inverse_kinematics.qpos_from_site_pose(
            physics=physics, site_name='gripperframe', target_pos=wp, inplace=True
        )
        if not ik_result.success:
            print(f"      [!] IK fallita sul waypoint {wp}")
            return None
        qpos_step = [physics.named.data.qpos[name][0] for name in MOTOR_NAMES]
        qpos_trajectory.append(qpos_step)
    return qpos_trajectory


def send_qpos_to_robot(robot, qpos_array):
    action = {}
    for i, name in enumerate(MOTOR_NAMES):
        action[f"{name}.pos"] = float(np.rad2deg(float(qpos_array[i])))
    robot.send_action(action)


def sync_sim_with_robot(robot, physics):
    obs = robot.get_observation()
    for name in MOTOR_NAMES:
        key = f"{name}.pos"
        if key in obs:
            physics.named.data.qpos[name] = np.deg2rad(float(obs[key]))
    physics.forward()


def get_true_position(robot, sim_physics, calibration, row, col):
    """legge angoli reali, calcola la posizione stimata e la corregge"""
    obs = robot.get_observation()
    qpos_rad = {name: np.deg2rad(float(obs[f"{name}.pos"])) for name in MOTOR_NAMES}
    model_xyz = sim_physics.forward_kinematics(qpos_rad)
    return calibration.correct(row, col, model_xyz)


# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("[Setup] Avvio ambiente e simulatore IK (dm_control)...")
    env = SimGridEnv(
        xml_path=XML_PATH, origin_xyz=GRID_ORIGIN, grid_shape=GRID_SHAPE,
        cell_size=CELL_SIZE, goal_sequence=None
    )

    print(f"[Setup] Connessione a {ROBOT_ID} su {ROBOT_PORT} ...")
    config = SOFollowerRobotConfig(port=ROBOT_PORT, id=ROBOT_ID)
    robot  = SO101NoGripper(config)
    robot.connect()
    print("[Setup] Robot connesso.\n")

    calibration = BilinearCorrection().load(CALIB_PATH)

    errors_mm = []

    try:
        for riga, colonna in TEST_WAYPOINTS:
            print(f"\n--- Movimento verso Cella ({riga}, {colonna}) ---")
            
            sync_sim_with_robot(robot, env.sim.physics)
            start_pos = env.sim.physics.named.data.site_xpos['gripperframe'].copy()
            
            # 1. Target Nominale Assoluto (Dove sta fisicamente la cella)
            target_x = env.sim.origin_xyz[0] + (colonna * CELL_SIZE)
            target_y = env.sim.origin_xyz[1] + (riga * CELL_SIZE)
            nominal_target_pos = np.array([target_x, target_y, SAFE_Z])

            # 2. Otteniamo l'offset (dx, dy, dz)
            offset = np.array(calibration.correct(riga, colonna, (0.0, 0.0, 0.0)))
            
            # 3. Target Compensato (SOMMIAMO l'errore per annullarlo, non lo sottraiamo!)
            compensated_target_pos = nominal_target_pos + offset
            
            print(f"  Target Nominale:   X: {nominal_target_pos[0]:.4f}, Y: {nominal_target_pos[1]:.4f}, Z: {nominal_target_pos[2]:.4f}")
            print(f"  Offset Applicato: dX: {offset[0]*1000:6.1f} mm, dY: {offset[1]*1000:6.1f} mm, dZ: {offset[2]*1000:6.1f} mm")

            # 4. Pianifichiamo verso il target INGANNEVOLE (compensato)
            traj = plan_safe_trajectory(env.sim.physics, start_pos, compensated_target_pos)
            if traj is None:
                print(f"  [!] Traiettoria compensata abortita (IK Failed).")
                continue

            # 5. Esecuzione sul robot
            for qpos_step in traj:
                send_qpos_to_robot(robot, qpos_step)
                time.sleep(TRAJ_DT)

            time.sleep(0.5)  # lascia assestare il braccio

            # 6. Verifica Software Corretta
            obs = robot.get_observation()
            qpos_rad = {name: np.deg2rad(float(obs[f"{name}.pos"])) for name in MOTOR_NAMES}
            model_xyz = env.sim.forward_kinematics(qpos_rad)
            
            # Se model_xyz = nominale + offset, allora la vera posizione fisica è model_xyz - offset
            true_xyz = np.array(model_xyz) - offset
            
            err_mm = float(np.linalg.norm(true_xyz - nominal_target_pos) * 1000)
            errors_mm.append(err_mm)

            print(f"  ✅ Errore residuo stimato post-movimento: {err_mm:.2f} mm")
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[!] Interruzione manuale")

    finally:
        robot.disconnect()
        print("\n[Setup] Robot disconnesso.")

    if errors_mm:
        print(f"\n{'='*50}")
        print(f"  Calibrazione Attiva Completata")
        print(f"  Scarto medio residuo stimato: {np.mean(errors_mm):.2f} mm")
        print(f"{'='*50}")


if __name__ == "__main__":
    main()