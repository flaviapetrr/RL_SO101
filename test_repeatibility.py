"""
test_repeatability.py
======================
Comanda il robot ALLO STESSO target ripetutamente (senza mai toccarlo a
mano, nessuna calibrazione applicata) e legge ogni volta la posizione
grezza via forward_kinematics() sugli angoli reali letti dagli encoder.

Serve per isolare una domanda semplice: se comando lo stesso identico
target N volte, il modello legge sempre (circa) la stessa posizione?

Se SI (scarto tra i tentativi piccolo, es. <5mm) -> il robot è ripetibile,
il rumore che vediamo nella calibrazione è nell'allineamento manuale a
occhio, non nel robot. Ha senso continuare a raffinare la calibrazione.

Se NO (scarto tra i tentativi grande, comparabile agli errori già visti)
-> il robot stesso non è ripetibile in modo consistente (backlash,
isteresi, tolleranze meccaniche) e nessuna mappa statica potrà mai
correggerlo bene: la variabilità va accettata come parte del training,
non "letta via calibrazione".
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

# punto da testare ripetutamente - cambialo per testare zone diverse
# (es. un punto vicino al centro, uno lontano, uno vicino alla base)
TEST_ROW, TEST_COL = 1, 5
N_REPEATS = 5

# se True, tra un tentativo e l'altro il braccio torna a HOME prima di
# ripartire verso il target - così testiamo anche l'isteresi legata alla
# direzione di approccio, non solo il rumore statico
RETURN_TO_HOME_BETWEEN = True

HOME_DEG = {
    "shoulder_pan": 0.0, "shoulder_lift": 0.0, "elbow_flex": 0.0,
    "wrist_flex": 90.0, "wrist_roll": 0.0,
}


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


def send_deg_to_robot(robot, deg_dict):
    robot.send_action({f"{name}.pos": val for name, val in deg_dict.items()})


def sync_sim_with_robot(robot, physics):
    """
    legge la posa REALE dal robot e la scrive nel simulatore -
    fondamentale prima di pianificare ogni traiettoria, altrimenti
    plan_safe_trajectory calcola start_pos dalla memoria interna del
    simulatore (che puo' essere disallineata dalla realta', es. dopo
    un movimento esterno come l'andata a HOME) invece che da dove il
    robot si trova DAVVERO adesso
    """
    obs = robot.get_observation()
    for name in MOTOR_NAMES:
        key = f"{name}.pos"
        if key in obs:
            physics.named.data.qpos[name] = np.deg2rad(float(obs[key]))
    physics.forward()


def move_to_cell(robot, env, row, col):
    # sincronizza SEMPRE il simulatore con la posizione reale attuale
    # prima di calcolare da dove partire - risolve il bug per cui
    # comandi ripetuti allo stesso target venivano scartati come "distanza zero"
    sync_sim_with_robot(robot, env.sim.physics)

    start_pos = env.sim.physics.named.data.site_xpos['gripperframe'].copy()
    target_x = env.sim.origin_xyz[0] + (col * CELL_SIZE)
    target_y = env.sim.origin_xyz[1] + (row * CELL_SIZE)
    target_pos = np.array([target_x, target_y, SAFE_Z])

    traj = plan_safe_trajectory(env.sim.physics, start_pos, target_pos)
    if traj is None:
        return False
    for qpos_step in traj:
        send_qpos_to_robot(robot, qpos_step)
        time.sleep(TRAJ_DT)
    return True


def read_raw_position(robot, sim_physics):
    """FK grezza sugli angoli reali - NESSUNA calibrazione applicata"""
    obs = robot.get_observation()
    qpos_rad = {name: np.deg2rad(float(obs[f"{name}.pos"])) for name in MOTOR_NAMES}
    return sim_physics.forward_kinematics(qpos_rad)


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

    print(f"Test ripetibilita' su target (row={TEST_ROW}, col={TEST_COL}), {N_REPEATS} tentativi\n")

    readings = []

    try:
        for i in range(N_REPEATS):
            if RETURN_TO_HOME_BETWEEN and i > 0:
                send_deg_to_robot(robot, HOME_DEG)
                time.sleep(1.5)

            ok = move_to_cell(robot, env, TEST_ROW, TEST_COL)
            if not ok:
                print(f"  tentativo {i+1}: IK fallita, salto")
                continue

            time.sleep(0.5)  # assestamento

            xyz = read_raw_position(robot, env.sim)
            readings.append(xyz)
            print(f"  tentativo {i+1}: posizione letta = "
                  f"x={xyz[0]:.4f} y={xyz[1]:.4f} z={xyz[2]:.4f}")

    except KeyboardInterrupt:
        print("\n[!] Interruzione manuale")

    finally:
        send_deg_to_robot(robot, HOME_DEG)
        time.sleep(1)
        robot.disconnect()
        print("\n[Setup] Robot disconnesso.")

    if len(readings) >= 2:
        arr = np.array(readings)
        mean_xyz = arr.mean(axis=0)
        spread_mm = np.linalg.norm(arr - mean_xyz, axis=1) * 1000
        pairwise_max_mm = 0.0
        for a in range(len(arr)):
            for b in range(a + 1, len(arr)):
                d = np.linalg.norm(arr[a] - arr[b]) * 1000
                pairwise_max_mm = max(pairwise_max_mm, d)

        print(f"\n{'='*50}")
        print(f"  media posizione:        {mean_xyz.round(4)}")
        print(f"  scarto medio dal centro: {spread_mm.mean():.1f} mm")
        print(f"  scarto max dal centro:   {spread_mm.max():.1f} mm")
        print(f"  distanza max tra due tentativi qualsiasi: {pairwise_max_mm:.1f} mm")
        print(f"{'='*50}")
        print("\nSe la distanza max tra tentativi e' gia' di diversi cm,")
        print("il robot stesso non e' ripetibile su questo target - nessuna")
        print("mappa di calibrazione statica potra' correggerlo in modo affidabile.")


if __name__ == "__main__":
    main()