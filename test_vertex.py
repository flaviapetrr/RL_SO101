"""
check_grid_orientation.py
==========================
Va SOLO ai 4 angoli della griglia, uno alla volta, e si ferma aspettando
Invio prima del prossimo - per capire con calma come è disposta
fisicamente la griglia rispetto al robot, senza correzioni, senza
calibrazione, solo IK diretta come in test_real.py.

Per ogni angolo annota:
    - è avanti o indietro rispetto alla base del robot?
    - è a sinistra o a destra, GUARDANDO NELLA STESSA DIREZIONE DEL ROBOT
      (cioè mettiti dietro al robot, guardando dove guarda lui - non di fronte a lui)
"""

import time
import numpy as np
from dm_control.utils import inverse_kinematics

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper
from sim_env import SimGridEnv

SAFE_Z      = 0.05
TRAJ_STEP_M = 0.005
TRAJ_DT     = 0.02

GRID_SHAPE  = (7, 7)
GRID_ORIGIN = (0.12, -0.105, 0.03)
CELL_SIZE   = 0.03
XML_PATH    = "model/scene.xml"

ROBOT_PORT  = "/dev/ttyACM0"
ROBOT_ID    = "kappa"

MOTOR_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
]

# i 4 angoli, in ordine - li visitiamo uno alla volta
CORNERS = [
    ("ANGOLO A", 0, 0),
    ("ANGOLO B", 0, 6),
    ("ANGOLO C", 6, 0),
    ("ANGOLO D", 6, 6),
]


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

    print("Mettiti DIETRO al robot, guardando nella stessa direzione in cui guarda lui.\n")
    input("Premi Invio per andare al primo angolo...")

    try:
        for label, riga, colonna in CORNERS:
            start_pos = env.sim.physics.named.data.site_xpos['gripperframe'].copy()
            target_x = env.sim.origin_xyz[0] + (colonna * CELL_SIZE)
            target_y = env.sim.origin_xyz[1] + (riga * CELL_SIZE)
            target_pos = np.array([target_x, target_y, SAFE_Z])

            traj = plan_safe_trajectory(env.sim.physics, start_pos, target_pos)
            if traj is None:
                print(f"  {label} (row={riga}, col={colonna}) - IK fallita, salto")
                continue

            for qpos_step in traj:
                send_qpos_to_robot(robot, qpos_step)
                time.sleep(TRAJ_DT)

            print(f"\n>>> {label}: row={riga}, col={colonna} <<<")
            print(f"    coordinate IK comandate: x={target_x:.3f} y={target_y:.3f}")
            input("    osserva dove si trova il gripper ORA, annota, poi premi Invio per il prossimo...")

    except KeyboardInterrupt:
        print("\n[!] Interruzione manuale")

    finally:
        robot.disconnect()
        print("\n[Setup] Robot disconnesso.")


if __name__ == "__main__":
    main()