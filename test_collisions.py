import time
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper

# --- CONFIGURAZIONE ---
ROBOT_PORT = "/dev/ttyACM0"  # Cambia se necessario
ROBOT_ID = "kappa"
ERROR_THRESHOLD = 4.0        # Gradi di errore per far scattare la collisione (DA TARARE)

MOTOR_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll"
]

def check_collision(robot, target_action):
    """
    Legge lo stato attuale del robot e lo confronta con il target.
    Ritorna True se un motore supera la soglia di errore.
    """
    obs = robot.get_observation()
    
    for name in MOTOR_NAMES:
        actual_pos = float(obs[f"{name}.pos"])
        target_pos = target_action[f"{name}.pos"]
        
        error = abs(actual_pos - target_pos)
        if error > ERROR_THRESHOLD:
            print(f"\nCOLLISIONE RILEVATA su {name}!")
            print(f"     Target: {target_pos:.1f}° | Reale: {actual_pos:.1f}° | Errore: {error:.1f}°")
            return True
            
    return False

def run_test():
    # 1. Inizializzazione
    print("Inizializzazione robot...")
    config = SOFollowerRobotConfig(port=ROBOT_PORT, id=ROBOT_ID)
    robot = SO101NoGripper(config)
    robot.connect()
    print("Robot connesso. Inizio test in 2 secondi...\n")
    time.sleep(2)

    # 2. Definiamo due posizioni per fare un movimento oscillatorio (spazzata)
    # Assicurati che questi valori siano sicuri per il tuo setup fisico!
    pos_A = {
        "shoulder_pan": -30.0, "shoulder_lift": 0.0, "elbow_flex": 0.0, 
        "wrist_flex": 90.0, "wrist_roll": 0.0
    }
    pos_B = {
        "shoulder_pan": 30.0, "shoulder_lift": 0.0, "elbow_flex": 0.0, 
        "wrist_flex": 90.0, "wrist_roll": 0.0
    }

    n_steps = 40      # Quanti micro-step per fare il movimento (determina la velocità)
    dt = 0.05         # Pausa tra i step
    
    try:
        while True:
            for target_pos in [pos_A, pos_B]:
                print(f"\n-> Muovo verso {target_pos['shoulder_pan']}...")
                
                # Leggiamo da dove partiamo
                obs = robot.get_observation()
                start_pos = {name: float(obs[f"{name}.pos"]) for name in MOTOR_NAMES}
                
                # Interpolazione lineare (movimento fluido)
                for step in range(1, n_steps + 1):
                    alpha = step / n_steps
                    
                    action = {}
                    for name in MOTOR_NAMES:
                        action[f"{name}.pos"] = start_pos[name] + alpha * (target_pos[name] - start_pos[name])

                    # Inviamo il comando
                    robot.send_action(action)
                    
                    # Pausa brevissima per dar tempo ai motori di muoversi
                    time.sleep(dt)

                    if step % 5 == 0:
                        obs = robot.get_observation()
                        print(f"\nStep {step}")
                        print(f"Target inviato: {action['shoulder_pan.pos']:.2f}")
                        print(f"Posizione reale: {obs['shoulder_pan.pos']:.2f}")
                        print(f"Errore attuale: {abs(obs['shoulder_pan.pos'] - action['shoulder_pan.pos']):.2f}")

                    # CONTROLLO COLLISIONE
                    if check_collision(robot, action):
                        print("\n[!] ROBOT BLOCCATO! Ferma il movimento di test.")
                        
                        # Movimento di sicurezza: diciamo al robot di restare fermo 
                        # esattamente dove si trova fisicamente ora, scaricando lo sforzo
                        safe_obs = robot.get_observation()
                        safe_action = {f"{name}.pos": float(safe_obs[f"{name}.pos"]) for name in MOTOR_NAMES}
                        robot.send_action(safe_action)
                        
                        print("[!] Test concluso. Premi CTRL+C per uscire.")
                        while True:
                            time.sleep(1) # Rimane qui all'infinito per sicurezza
                
                time.sleep(1) # Pausa quando raggiunge la fine della corsa prima di tornare indietro

    except KeyboardInterrupt:
        print("\nInterruzione manuale.")
    finally:
        robot.disconnect()
        print("Robot disconnesso.")

if __name__ == "__main__":
    run_test()