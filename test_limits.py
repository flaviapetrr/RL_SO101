"""
check_joint_limits.py
======================
Per i target sospetti, calcola l'IK (senza muovere il robot reale) e
confronta l'angolo di ogni giunto con il range fisico consentito
dall'attuatore nel modello MuJoCo. Se un angolo richiesto è fuori range,
significa che il braccio non può raggiungere fisicamente quel target -
l'IK "riesce" matematicamente ma il comando viene saturato al limite,
spiegando un errore costante sullo stesso bordo della griglia.
"""

import numpy as np
from dm_control.utils import inverse_kinematics
from sim_env import SimGridEnv

GRID_SHAPE  = (7, 7)
GRID_ORIGIN = (0.135, -0.09, 0.03)
CELL_SIZE   = 0.03
XML_PATH    = "model/scene.xml"
SAFE_Z      = 0.07

MOTOR_NAMES = [
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll",
]

# i punti sospetti - modifica se vuoi controllarne altri
CHECK_POINTS = [(0, 0), (0, 3), (0, 6), (3, 6)]


def main():
    env = SimGridEnv(
        xml_path=XML_PATH, origin_xyz=GRID_ORIGIN, grid_shape=GRID_SHAPE,
        cell_size=CELL_SIZE, goal_sequence=None
    )
    physics = env.sim.physics
    model = physics.model

    # leggo il ctrlrange di ciascun attuatore rilevante direttamente dal modello
    limits = {}
    for name in MOTOR_NAMES:
        actuator_id = model.name2id(name, 'actuator')
        ctrlrange = model.actuator_ctrlrange[actuator_id]
        limits[name] = (float(ctrlrange[0]), float(ctrlrange[1]))
        print(f"  {name}: ctrlrange = [{np.rad2deg(ctrlrange[0]):.1f}, "
              f"{np.rad2deg(ctrlrange[1]):.1f}] gradi")

    print()

    for row, col in CHECK_POINTS:
        x = GRID_ORIGIN[0] + (col * CELL_SIZE)
        y = GRID_ORIGIN[1] + (row * CELL_SIZE)
        z = SAFE_Z

        ik_result = inverse_kinematics.qpos_from_site_pose(
            physics=physics, site_name='gripperframe',
            target_pos=[x, y, z], inplace=False
        )

        print(f"--- target (row={row}, col={col}) -> x={x:.3f} y={y:.3f} z={z:.3f} ---")
        print(f"    IK success flag: {ik_result.success}")

        for name in MOTOR_NAMES:
            idx = physics.named.data.qpos.axes.row.names.index(name)
            angle_rad = ik_result.qpos[idx]
            angle_deg = np.rad2deg(angle_rad)
            lo, hi = limits[name]
            lo_deg, hi_deg = np.rad2deg(lo), np.rad2deg(hi)
            saturated = not (lo <= angle_rad <= hi)
            flag = "  <-- FUORI RANGE (saturerebbe qui)" if saturated else ""
            print(f"    {name}: soluzione IK = {angle_deg:.1f} gradi "
                  f"(range: [{lo_deg:.1f}, {hi_deg:.1f}]){flag}")
        print()


if __name__ == "__main__":
    main()