"""
place_grid.py
=============
Assistente per il posizionamento fisico della griglia sul tavolo.
Usa il braccio robotico come "puntatore" per indicarti dove il 
simulatore si aspetta di trovare gli angoli della griglia.
"""

import time
from sim_env import SimGridEnv
from robot import RealRobotExecutor

# --- CONFIGURAZIONE ---
XML_PATH    = "./model/scene.xml"
GRID_ORIGIN = (0.135, -0.09, 0.03) 
GRID_SHAPE  = (7, 7)
CELL_SIZE   = 0.03
ROBOT_PORT  = "/dev/ttyACM0"
ROBOT_ID    = "kappa"

# Un'altezza molto bassa per farti mirare bene sul foglio senza toccarlo
POINTER_Z   = 0.015  

def main():
    print("="*60)
    print(" ASSISTENTE POSIZIONAMENTO GRIGLIA")
    print("="*60)
    
    env = SimGridEnv(
        xml_path=XML_PATH, 
        origin_xyz=GRID_ORIGIN, 
        grid_shape=GRID_SHAPE, 
        cell_size=CELL_SIZE
    )

    executor = RealRobotExecutor(
        port=ROBOT_PORT,
        robot_id=ROBOT_ID,
        sim_env=env.unwrapped,
        safe_z=POINTER_Z,      # Usiamo l'altezza da puntatore
        traj_dt=0.02,
        n_interp_steps=30,
        max_steps=100
    )

    executor.connect()
    
    # Gli angoli della tua griglia 7x7
    corners = [
        (0, 0, "In alto a Sinistra"),
        (0, 6, "In alto a Destra"),
        (6, 6, "In basso a Destra"),
        (6, 0, "In basso a Sinistra")
    ]

    try:
        input("\n[PREPARAZIONE] Metti la griglia libera sul tavolo. Premi INVIO per iniziare...")
        
        for row, col, nome in corners:
            print(f"\n---> Muovo il robot verso l'angolo: {nome} (Cella {row}, {col})")
            
            # Sfruttiamo il tuo metodo esistente per muovere il robot
            success = executor._move_to_cell(row, col)
            
            if not success:
                print("  [!] IK fallita. Il punto è fuori portata.")
                continue
                
            print("  ✅ Raggiunto.")
            print(f"  AZIONE: Fai scivolare il foglio in modo che la cella ({row},{col}) sia sotto la punta.")
            input("  Quando è perfettamente allineata, premi INVIO per passare al prossimo angolo...")

        print("\n" + "="*60)
        print(" POSIZIONAMENTO COMPLETATO!")
        print(" Ora puoi fissare definitivamente la griglia al tavolo con lo scotch.")
        print("="*60)

    except KeyboardInterrupt:
        print("\nInterrotto manualmente.")
    finally:
        print("Ritorno alla posizione Home...")
        executor.go_to_home()
        time.sleep(1)
        executor.disconnect()

if __name__ == "__main__":
    main()