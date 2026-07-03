# conda activate /home/etu-admin/Desktop/Flavia/internship/cyu_tut

import time
import mujoco.viewer
from sim_env import SimGridEnv

# --- CONFIG ---
PAUSE_BETWEEN_MOVES = 2.0

GRID_SHAPE  = (10, 10)
GRID_ORIGIN = (0.10, -0.15, 0.02)
CELL_SIZE   = 0.03
XML_PATH    = "./model/scene.xml"

POINTS      = [(9, 1),
               (5, 9),
               (0, 1)
              ]

def main():

    print("[TEST]   init SimGridEnv")
    env = SimGridEnv(
        xml_path=XML_PATH,
        origin_xyz=GRID_ORIGIN,
        grid_shape=GRID_SHAPE,
        cell_size=CELL_SIZE,
        goal_sequence=None
    )
    
    print("[TEST]   done - opening viewwr")

    with mujoco.viewer.launch_passive(env.physics.model.ptr, env.physics.data.ptr) as viewer:
        time.sleep(1.0)

        for i, (row, col) in enumerate(POINTS):
            print("─" * 60)
            print(f"move {i+1}/{len(POINTS)} - target: row {row}, col {col}")

            success = env.sim.move_to(row, col)

            if success:
                print("[TEST]   convergence")
                viewer.sync()
            else:
                print("[TEST]   ik failed")

            time.sleep(PAUSE_BETWEEN_MOVES)

        print("─" * 60)
        print("[TEST]   test completed")
        
        while viewer.is_running():
            time.sleep(0.1)

if __name__ == "__main__":
    main()