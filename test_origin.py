"""
find_origin.py
==============
Metodo passivo per trovare l'origine della griglia.
Spegne i motori, ti fa appoggiare il braccio a mano sulla cella (0,0)
e calcola le coordinate esatte da inserire nel tuo main.py.
"""

import time
import numpy as np
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper
from sim_physics import SO101Physics

# --- CONFIGURAZIONE ---
ROBOT_PORT  = "/dev/ttyACM0"
ROBOT_ID    = "kappa"
XML_PATH    = "./model/scene.xml"

MOTOR_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"
]

def main():
    print("="*60)
    print(" TROVA ORIGINE PASSIVO (ZERO SFORZO)")
    print("="*60)

    # Inizializziamo una fisica "dummy" solo per usare la sua matematica FK
    # I parametri della griglia qui non importano, ci serve solo il robot
    sim = SO101Physics(xml_path=XML_PATH, origin_xyz=(0,0,0), grid_shape=(1,1), cell_size=0.1)

    print(f"Connessione al robot su {ROBOT_PORT}...")
    config = SOFollowerRobotConfig(port=ROBOT_PORT, id=ROBOT_ID)
    robot = SO101NoGripper(config)
    robot.connect()

    try:
        print("\n[ATTENZIONE] Sto per disattivare la coppia (Torque OFF).")
        print("Tieni il braccio con la mano per evitare che cada di colpo sul tavolo!")
        time.sleep(3)
        
        # Rendiamo il braccio "molle"
        robot.bus.disable_torque()

        print("\n ---> BRACCIO LIBERO <---")
        print(" 1. Muovi il braccio con la mano.")
        print(" 2. Appoggia la punta ESATTAMENTE sul centro della cella (0,0).")
        input(" 3. Tienilo fermo lì e premi INVIO...")

        # Leggiamo gli angoli reali in quel momento
        obs = robot.get_observation()
        qpos_rad = {name: np.deg2rad(float(obs[f"{name}.pos"])) for name in MOTOR_NAMES}
        
        # Usiamo il simulatore per tradurre gli angoli in X, Y, Z
        xyz = sim.forward_kinematics(qpos_rad)

        print("\n" + "="*60)
        print(" FATTO! Copia questo valore nel tuo main.py e in env.py:")
        print(f" GRID_ORIGIN = ({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f})")
        print("="*60)

    except KeyboardInterrupt:
        print("\nInterrotto.")
    finally:
        print("\n[ATTENZIONE] Riattivo la coppia. Tieni il braccio un attimo...")
        
        # Leggiamo l'ultima posizione e gliela mandiamo prima di attivare la coppia
        # così non fa scatti violenti per tornare alla posizione precedente
        obs = robot.get_observation()
        safe_action = {f"{name}.pos": float(obs[f"{name}.pos"]) for name in MOTOR_NAMES}
        robot.send_action(safe_action)
        
        robot.bus.enable_torque()
        robot.disconnect()

if __name__ == "__main__":
    main()
