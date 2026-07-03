"""
guided measurement script to build the bilinear Cartesian correction map
for the real SO-101 arm

procedure per calibration point (row, col):
    1. commands the physical robot to the nominal target, exactly like
       RealRobotExecutor._move_to_cell() does during training
    2. records commanded_xyz = FK on the joint angles that were commanded
       (this is what the model THINKS it just achieved)
    3. operator manually corrects the arm (backdrive under low torque, or
       LeRobot teleop) until the gripper tip is precisely above the true
       physical target mark on the table
    4. operator presses Enter -> script reads the CORRECTED joint angles
       from the real encoders and runs FK on them to get actual_xyz (the
       physically true position)
    5. after all points: fits BilinearCorrection and saves it to disk

run this once per physical setup, and again whenever the arm is
re-mounted, re-zeroed, or the table/grid is physically moved
"""
import time
import numpy as np
from robot import RealRobotExecutor, MOTOR_NAMES
from calibration import BilinearCorrection

# --- CONFIG ------------------------------------------------------------
# which grid coordinates to calibrate on: must be a regular subgrid.
# include both edges of your RL grid (row/col 0 and rows-1/cols-1) since
# extrapolation past the calibrated area is less reliable than
# interpolation inside it. 3x3 (corners+center+edge midpoints) is a
# reasonable starting density for a 7x7 grid - go denser only if the
# residual error stays large after this first pass
CALIB_ROWS = [0, 3, 6]
CALIB_COLS = [0, 3, 6]
SAFE_Z     = 0.07
SAVE_PATH  = "calib_map.npz"


def run_calibration(executor: RealRobotExecutor, save_path=SAVE_PATH):
    executor.connect()
    executor.go_to_home()

    n_r, n_c = len(CALIB_ROWS), len(CALIB_COLS)
    commanded_xyz = np.zeros((n_r, n_c, 3))
    actual_xyz    = np.zeros((n_r, n_c, 3))

    total = n_r * n_c
    count = 0

    for i, row in enumerate(CALIB_ROWS):
        for j, col in enumerate(CALIB_COLS):
            count += 1
            print(f"\n--- calibration point {count}/{total}: (row={row}, col={col}) ---")

            # same IK + command path used during real training episodes
            success = executor.sim_env.sim.move_to(row, col, z_override=SAFE_Z)
            if not success:
                raise RuntimeError(f"IK failed at calibration point ({row},{col})")

            physics = executor.sim_env.physics
            target_deg = {}
            for name in MOTOR_NAMES:
                rad = float(physics.named.data.qpos[name][0])
                target_deg[name] = float(np.rad2deg(rad))

            executor._interpolate_to(target_deg)

            # model's belief of where it just sent the arm (FK on commanded angles)
            commanded_xyz[i, j] = executor.sim_env.sim.physics.named.data.site_xpos['gripperframe'].copy()

            # torque must be OFF to be able to move the joints by hand -
            # otherwise the servos hold position and feel rigid
            time.sleep(5)
            executor.robot.bus.disable_torque()

            input("  torque disabled - jog/backdrive the arm until the gripper "
                  "tip is exactly over the true target mark, then press Enter...")

            # true joint angles after manual physical correction
            obs = executor.robot.get_observation()
            qpos_rad = {name: np.deg2rad(float(obs[f"{name}.pos"])) for name in MOTOR_NAMES}
            actual_xyz[i, j] = executor.sim_env.sim.forward_kinematics(qpos_rad)

            # IMPORTANT: while torque was off, the servo's internal
            # Goal_Position register still held the OLD commanded target.
            # re-enabling torque without updating it would snap the arm
            # back toward that stale target instead of holding the
            # position we just measured by hand. so we re-send the
            # just-measured position as the new goal BEFORE enabling
            # torque, so nothing jumps.
            current_deg = {name: float(obs[f"{name}.pos"]) for name in MOTOR_NAMES}
            executor.robot.send_action({f"{name}.pos": val for name, val in current_deg.items()})

            # torque back ON before commanding the next calibration point
            # (or go_to_home at the end)
            executor.robot.bus.enable_torque()

            err = np.linalg.norm(np.array(actual_xyz[i, j]) - np.array(commanded_xyz[i, j]))
            print(f"  measured error at this point: {err*1000:.1f} mm")

    executor.go_to_home()
    executor.disconnect()

    calib = BilinearCorrection()
    calib.fit(CALIB_ROWS, CALIB_COLS, commanded_xyz, actual_xyz)
    calib.save(save_path)

    return calib


if __name__ == "__main__":
    
    # sim_env must be built with the SAME xml_path / origin_xyz /
    # grid_shape / cell_size you use during training - otherwise the
    # correction map won't line up with the workspace training actually uses
    from sim_env import SimGridEnv

    sim_env = SimGridEnv(
        xml_path="model/scene.xml",   # <- set to your actual path
        origin_xyz=(0.135, -0.09, 0.03),               # <- set to your actual origin
        grid_shape=(7, 7),                          # <- match your training grid
        cell_size=0.03,                             # <- set to your actual cell size
    )

    executor = RealRobotExecutor(
        port="/dev/ttyACM0",     # <- set to your actual port
        robot_id="kappa",
        sim_env=sim_env,
    )

    run_calibration(executor)