# conda activate /home/etu-admin/Desktop/Flavia/internship/cyu_tut
"""
test_real_robust.py
===================
Esecuzione fluida della Cinematica Inversa (dm_control) sul robot SO-100.
Usa interpolazione cartesiana per evitare scatti improvvisi.
"""

import time
import numpy as np
from dm_control.utils import inverse_kinematics

from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper
from sim_env import SimGridEnv

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURAZIONE SICUREZZA E TRAIETTORIA
# ─────────────────────────────────────────────────────────────────────────────
SAFE_Z      = 0.05    # METRI: 5 cm dal tavolo. Intoccabile.
TRAJ_STEP_M = 0.005   # METRI: Calcola l'IK ogni 5 mm di spostamento
TRAJ_DT     = 0.02    # SECONDI: Pausa tra i micro-movimenti (50 Hz, molto fluido)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURAZIONE AMBIENTE E ROBOT
# ─────────────────────────────────────────────────────────────────────────────
GRID_SHAPE  = (7, 7)
GRID_ORIGIN = (0.12, -0.105, 0.03) # in meters, (x, y, z)    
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

WAYPOINTS_LOGICI = [
    (0, 0), 
    (0, 3), 
    (0, 6),
    (3, 3),
    (4, 2),
    (2, 4),
    (3, 6), 
    (6, 6), # (row, col), (0, 0) is bottom right
    (6, 0), # (row, col), (0, 0) is bottom right
    (3, 0),
    (0, 0)
    ]
# ─────────────────────────────────────────────────────────────────────────────
# HELPERS HARDWARE & SINCRONIZZAZIONE
# ─────────────────────────────────────────────────────────────────────────────

def sync_sim_with_robot(robot, physics):
    """Legge la posa reale dal robot e la copia nel simulatore MuJoCo."""
    obs = robot.get_observation()
    for name in MOTOR_NAMES:
        key = f"{name}.pos"
        if key in obs:
            # Converte da Gradi Reali a Radianti MuJoCo
            rad_urdf = np.deg2rad(float(obs[key]))
            physics.named.data.qpos[name] = rad_urdf
    
    # Aggiorna la cinematica interna del simulatore
    physics.forward()

def send_qpos_to_robot(robot, qpos_array):
    """Invia un array di radianti al robot fisico nel formato che si aspetta."""
    action = {}
    for i, name in enumerate(MOTOR_NAMES):
        rad_val = float(qpos_array[i])
        deg_val = np.rad2deg(rad_val)
        action[f"{name}.pos"] = float(deg_val)
    
    # Invia fisicamente l'azione
    robot.send_action(action)


# ─────────────────────────────────────────────────────────────────────────────
# PIANIFICATORE DI TRAIETTORIA
# ─────────────────────────────────────────────────────────────────────────────

def plan_safe_trajectory(physics, start_pos, target_pos):
    """
    Crea una lista di micro-passaggi Cartesiani e calcola l'IK per ognuno.
    Garantisce che il braccio si muova in linea retta senza impazzire.
    """
    dist = np.linalg.norm(target_pos - start_pos)
    if dist < 1e-4:
        return []

    # Calcoliamo quanti step da 5mm ci servono
    n_steps = max(1, int(np.ceil(dist / TRAJ_STEP_M)))
    
    # Creiamo i punti lungo la linea
    cartesian_waypoints = [start_pos + (i / n_steps) * (target_pos - start_pos) for i in range(1, n_steps + 1)]
    
    qpos_trajectory = []
    
    # Calcoliamo l'IK in modo sequenziale (Inplace=True)
    # Questo è fondamentale: la soluzione di un punto diventa la partenza del successivo
    for wp in cartesian_waypoints:
        ik_result = inverse_kinematics.qpos_from_site_pose(
            physics=physics,
            site_name='gripperframe',
            target_pos=wp,
            inplace=True  # Aggiorna direttamente la simulazione passo-passo
        )
        
        if not ik_result.success:
            print(f"      [!] Collisione o Singolarità prevista! IK fallita sul waypoint {wp}")
            return None # Interrompe l'intera traiettoria se un punto è pericoloso
            
        # Estraiamo i 5 motori rilevanti e salviamo lo step
        qpos_step = [physics.named.data.qpos[name][0] for name in MOTOR_NAMES]
        qpos_trajectory.append(qpos_step)
        
    return qpos_trajectory


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print(" AVVIO MODALITA' ROBUSTA: IL ROBOT REALE SI MUOVERA'")
    print("=" * 60)
    time.sleep(2)

    print("[Setup] Avvio ambiente e simulatore IK (dm_control)...")
    env = SimGridEnv(
        xml_path=XML_PATH,
        origin_xyz=GRID_ORIGIN,
        grid_shape=GRID_SHAPE,
        cell_size=CELL_SIZE,
        goal_sequence=None
    )

    print(f"[Setup] Connessione a {ROBOT_ID} su {ROBOT_PORT} ...")
    config = SOFollowerRobotConfig(port=ROBOT_PORT, id=ROBOT_ID)
    robot  = SO101NoGripper(config)
    robot.connect()
    print("[Setup] Robot connesso. Torque ON.\n")

    try:
        for i, (riga, colonna) in enumerate(WAYPOINTS_LOGICI):
        
            # start_pos dalla sim (NON dal robot reale)
            start_pos = env.sim.physics.named.data.site_xpos['gripperframe'].copy()

            target_x = env.sim.origin_xyz[0] + (colonna * CELL_SIZE)
            target_y = env.sim.origin_xyz[1] + (riga * CELL_SIZE)
            target_pos = np.array([target_x, target_y, SAFE_Z])

            # IK sequenziale inplace=True dalla posizione SIM (non robot reale)
            traj = plan_safe_trajectory(env.sim.physics, start_pos, target_pos)

                
            print(f"  ✓ Percorso calcolato: {len(traj)} micro-step (Passi da {TRAJ_STEP_M*1000}mm)")

            # 4. ESECUZIONE FLUIDA
            print("  [>] Inizio movimento fisico...")
            for qpos_step in traj:
                send_qpos_to_robot(robot, qpos_step)
                time.sleep(TRAJ_DT) # Pausa di 20ms per creare fluidità
            if traj is None:
                print("  ⚠ Traiettoria abortita per sicurezza. Punto fuori range.")
                continue

            print("  [■] Movimento completato.")
            time.sleep(2) # Pausa prima del prossimo waypoint

    except KeyboardInterrupt:
        print("\n[!] INTERRUZIONE DI EMERGENZA RILEVATA (Ctrl+C)")

    finally:
        robot.disconnect()
        print("[Setup] Robot disconnesso (Torque OFF).")

if __name__ == "__main__":
    main()