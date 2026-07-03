"""
test_calibration.py
====================
Verifica quanto la mappa di calibrazione bilineare (calib_map.npz) si
comporta bene sulla griglia - nessun movimento correttivo, solo lettura.

Per ogni cella di test:
    1. muove il robot al target nominale (stesso path IK di test_real.py)
    2. legge gli angoli reali e li corregge con la mappa calibrata
    3. stampa target comandato vs posizione vera stimata + scarto in mm
    4. stampa la cella "vera" stimata (nearest cell) vs quella comandata

Include sia punti USATI in calibrazione (per controllare la coerenza)
sia punti INTERMEDI mai misurati direttamente (per vedere se
l'interpolazione bilineare generalizza in modo sensato).
"""

import time
import numpy as np
from dm_control.utils import inverse_kinematics

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper
from sim_env import SimGridEnv
from calibration import BilinearCorrection

# ─────────────────────────────────────────────────────────────────────────────
SAFE_Z      = 0.05    # stessa Z bassa usata in test_real.py - solo per visibilità,
                       # la calibrazione XY resta valida, ma nota: la mappa non è
                       # funzione di Z, quindi se qui usi una Z molto diversa da
                       # quella usata durante calibrate_workspace.py il dz stimato
                       # potrebbe non essere affidabile quanto dx/dy
TRAJ_STEP_M = 0.005
TRAJ_DT     = 0.02
CALIB_PATH  = "calib_map.npz"

GRID_SHAPE  = (7, 7)
GRID_ORIGIN = (0.135, -0.09, 0.03)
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

# punti di calibrazione usati in calibrate_workspace.py, per controllo di coerenza
CALIB_POINTS = [(0, 0), (0, 3), (0, 6), (3, 0), (3, 3), (3, 6), (6, 0), (6, 3), (6, 6)]

# punti MAI misurati direttamente - test di generalizzazione dell'interpolazione
INTERP_POINTS = [(1, 1), (1, 5), (2, 3), (4, 3), (5, 1), (5, 5)]

TEST_WAYPOINTS = CALIB_POINTS + INTERP_POINTS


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
    """legge la posa REALE dal robot e la scrive nel simulatore prima di pianificare"""
    obs = robot.get_observation()
    for name in MOTOR_NAMES:
        key = f"{name}.pos"
        if key in obs:
            physics.named.data.qpos[name] = np.deg2rad(float(obs[key]))
    physics.forward()


def get_true_position(robot, sim_physics, calibration, row, col):
    """legge angoli reali, corregge, NESSUN movimento"""
    obs = robot.get_observation()
    qpos_rad = {name: np.deg2rad(float(obs[f"{name}.pos"])) for name in MOTOR_NAMES}
    model_xyz = sim_physics.forward_kinematics(qpos_rad)
    return calibration.correct(row, col, model_xyz)


def get_true_grid_cell(true_xyz, origin_xyz, cell_size, rows, cols):
    """
    Restituisce (row, col, out_of_grid).
    row/col sono i valori arrotondati SENZA clip - possono essere
    negativi o >= rows/cols. out_of_grid=True se il punto stimato è
    genuinamente fuori dall'area della griglia fisica: NON viene mai
    forzato dentro range per non nascondere un errore grande.
    """
    x, y, _ = true_xyz
    col_raw = (x - origin_xyz[0]) / cell_size
    row_raw = (y - origin_xyz[1]) / cell_size

    row = int(round(row_raw))
    col = int(round(col_raw))

    out_of_grid = not (0 <= row < rows and 0 <= col < cols)
    return row, col, out_of_grid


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
    cell_mismatches = 0

    try:
        for riga, colonna in TEST_WAYPOINTS:
            tag = "CALIB" if (riga, colonna) in CALIB_POINTS else "INTERP"

            sync_sim_with_robot(robot, env.sim.physics)
            start_pos = env.sim.physics.named.data.site_xpos['gripperframe'].copy()
            target_x = env.sim.origin_xyz[0] + (colonna * CELL_SIZE)
            target_y = env.sim.origin_xyz[1] + (riga * CELL_SIZE)
            target_pos = np.array([target_x, target_y, SAFE_Z])

            traj = plan_safe_trajectory(env.sim.physics, start_pos, target_pos)
            if traj is None:
                print(f"  [{tag}] ({riga},{colonna}) - traiettoria abortita, salto")
                continue

            for qpos_step in traj:
                send_qpos_to_robot(robot, qpos_step)
                time.sleep(TRAJ_DT)

            time.sleep(0.5)  # lascia assestare il braccio prima di leggere

            true_xyz = get_true_position(robot, env.sim, calibration, riga, colonna)
            err_mm = float(np.linalg.norm(np.array(true_xyz) - target_pos) * 1000)
            errors_mm.append(err_mm)

            true_row, true_col, out_of_grid = get_true_grid_cell(true_xyz, GRID_ORIGIN, CELL_SIZE, *GRID_SHAPE)
            mismatch = out_of_grid or (true_row, true_col) != (riga, colonna)
            cell_mismatches += int(mismatch)

            if out_of_grid:
                flag = "  <-- FUORI GRIGLIA!"
            elif mismatch:
                flag = "  <-- cella diversa!"
            else:
                flag = ""
            print(f"  [{tag}] target ({riga},{colonna}) | vera stimata: "
                  f"({true_row},{true_col}) | scarto: {err_mm:.1f} mm{flag}")

            time.sleep(1)

    except KeyboardInterrupt:
        print("\n[!] Interruzione manuale")

    finally:
        robot.disconnect()
        print("\n[Setup] Robot disconnesso.")

    if errors_mm:
        print(f"\n{'='*50}")
        print(f"  scarto medio: {np.mean(errors_mm):.1f} mm")
        print(f"  scarto max:   {np.max(errors_mm):.1f} mm")
        print(f"  celle con mismatch: {cell_mismatches}/{len(errors_mm)}")
        print(f"{'='*50}")


if __name__ == "__main__":
    main()