#!/usr/bin/env python3
"""
Standalone test for closed-loop cartesian correction on SO-101.

Instead of running the full RL training loop, this script moves the
physical robot to a handful of grid cells (corners + center), reads
back where it actually ended up, and corrects the IK target in
cartesian space until the error is below a tolerance (or max
iterations is hit).

This isolates the sim<->real mismatch problem from the RL pipeline so
it's fast to iterate on.

FILL IN THE CONFIG BLOCK BELOW before running.
"""

import time
import numpy as np
from dm_control.utils import inverse_kinematics

from sim_physics import SO101Physics
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from so101_nogripper import SO101NoGripper

# CONFIG

XML_PATH    = "model/scene.xml"      # MuJoCo scene XML
ORIGIN_XYZ  = (0.15, -0.09, 0.03)    # world (x,y,z) of grid cell (0,0), metres
GRID_SHAPE  = (7, 7)                 # (rows, cols)
CELL_SIZE   = 0.03                   # metres
SAFE_Z      = 0.07                   # height above table for cartesian moves

PORT        = "/dev/ttyACM0"
ROBOT_ID    = "kappa"

MOTOR_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

MAX_CORRECTION_ITERS = 3
ERROR_TOL_M          = 0.005   # 5mm, stop correcting once error is below this
N_INTERP_STEPS       = 20
TRAJ_DT              = 0.02

HOME_DEG = {
    "shoulder_pan": 0.0,
    "shoulder_lift": 0.0,
    "elbow_flex": 0.0,
    "wrist_flex": 90.0,
    "wrist_roll": 0.0,
}

def interpolate_cartesian(physics, robot, target_pos, n_steps=N_INTERP_STEPS, dt=TRAJ_DT):
    """
    Moves the end-effector in a STRAIGHT LINE in cartesian space,
    solving IK at each intermediate waypoint.

    This replaces joint-space linear interpolation (interpolate_to),
    which produces curved cartesian paths because forward kinematics
    is nonlinear - interpolating degrees linearly does NOT correspond
    to a straight line in xyz, especially over larger moves.

    Each waypoint's IK is seeded from the PREVIOUS waypoint's solution
    (not a fixed seed like HOME_DEG) so consecutive solves stay on the
    same kinematic branch and the motion stays smooth/continuous.
    """
    real_deg = read_real_deg(robot)
    current_pos = fk_from_deg(physics, real_deg)
    seed = real_deg
    last_deg = real_deg

    for i in range(1, n_steps + 1):
        alpha = i / n_steps
        waypoint = current_pos + alpha * (target_pos - current_pos)

        waypoint_deg = ik_to_pos(physics, waypoint, seed_deg=seed, verbose=False)
        if waypoint_deg is None:
            print(f"    [WARN] IK failed at waypoint {i}/{n_steps}, holding last pose")
            continue

        robot.send_action({f"{name}.pos": deg for name, deg in waypoint_deg.items()})
        time.sleep(dt)
        seed = waypoint_deg
        last_deg = waypoint_deg

    return last_deg


def ik_to_pos(physics, target_pos, seed_deg=None, verbose=True):
    """
    Runs IK for an arbitrary cartesian target (not tied to a grid cell),
    applies it via ctrl, settles the sim, and returns the resulting
    joint angles in degrees.

    Mirrors SO101Physics.move_to() but takes a raw xyz instead of (row, col).

    seed_deg: if provided, physics.named.data.qpos is set to this pose
    BEFORE calling IK, so dm_control's Jacobian solver always starts
    from a known, consistent configuration instead of warm-starting
    from whatever the previous IK call happened to converge to (which
    near singularities can bias it into a bad branch, e.g. elbow-up
    instead of elbow-down).
    """
    if seed_deg is not None:
        for name, deg in seed_deg.items():
            physics.named.data.qpos[name] = np.deg2rad(deg)
        physics.forward()

    ik_result = inverse_kinematics.qpos_from_site_pose(
        physics=physics,
        site_name='gripperframe',
        target_pos=target_pos,
        inplace=False
    )

    print(f"      [IK] success={ik_result.success} steps={ik_result.steps} "
          f"err_norm={ik_result.err_norm:.5f}") if verbose else None

    if not ik_result.success:
        return None

    physics.data.ctrl[:] = ik_result.qpos[:len(physics.data.ctrl)]
    for _ in range(300):
        physics.step()

    result_deg = {name: float(np.rad2deg(physics.named.data.qpos[name][0])) for name in MOTOR_NAMES}
    if verbose:
        print(f"      [IK] joint degrees: { {k: round(v,1) for k,v in result_deg.items()} }")
    return result_deg


def fk_from_deg(physics, joint_deg):
    """
    Sets physics qpos directly from a dict of {joint_name: degrees} and
    returns the resulting gripperframe cartesian position.

    Pure kinematics - no ctrl, no stepping. Used to check where the
    REAL robot's reported joint angles would put the end effector,
    according to the sim model.
    """
    for name, deg in joint_deg.items():
        physics.named.data.qpos[name] = np.deg2rad(deg)
    physics.forward()  # mj_forward equivalent
    return np.array(physics.named.data.site_xpos['gripperframe'])


def interpolate_to(robot, target_deg, n_steps=N_INTERP_STEPS, dt=TRAJ_DT):
    """Sends n_steps interpolated commands from current pose to target_deg."""
    obs = robot.get_observation()
    current = {name: float(obs[f"{name}.pos"]) for name in MOTOR_NAMES}

    for i in range(1, n_steps + 1):
        alpha = i / n_steps
        action = {}
        for name in MOTOR_NAMES:
            action[f"{name}.pos"] = current[name] + alpha * (target_deg[name] - current[name])
        robot.send_action(action)
        time.sleep(dt)


def read_real_deg(robot):
    obs = robot.get_observation()
    return {name: float(obs[f"{name}.pos"]) for name in MOTOR_NAMES}


def test_cell(physics, robot, row, col, origin_xyz, cell_size, safe_z):
    """
    Moves to (row, col), applies closed-loop cartesian correction, and
    returns a list of (iteration, error_m) tuples.
    """
    target_x = origin_xyz[0] + (col * cell_size)
    target_y = origin_xyz[1] + (row * cell_size)
    target_z = safe_z
    target_pos = np.array([target_x, target_y, target_z])

    correction = np.zeros(3)
    errors = []

    for it in range(MAX_CORRECTION_ITERS):
        commanded_pos = target_pos + correction

        target_deg = interpolate_cartesian(physics, robot, commanded_pos)
        if target_deg is None:
            print(f"    iter {it}: cartesian interpolation failed toward {commanded_pos}")
            break

        time.sleep(0.3)  # let it settle physically

        real_deg = read_real_deg(robot)
        real_pos = fk_from_deg(physics, real_deg)

        error_vec = target_pos - real_pos
        error_norm = float(np.linalg.norm(error_vec))
        errors.append((it, error_norm))

        print(f"    iter {it}: error = {error_norm*100:.2f} cm  "
              f"(target={target_pos.round(3)}, real={real_pos.round(3)})")

        if error_norm < ERROR_TOL_M:
            break

        # feed-forward correction: push next IK target by the observed error
        correction += error_vec

    return errors


def main():
    print(f"[CONFIG] ORIGIN_XYZ={ORIGIN_XYZ}  GRID_SHAPE={GRID_SHAPE}  CELL_SIZE={CELL_SIZE}  SAFE_Z={SAFE_Z}")
    print("[SIM] loading physics model...")
    sim = SO101Physics(XML_PATH, ORIGIN_XYZ, GRID_SHAPE, CELL_SIZE)

    print("[REAL] connecting to robot...")
    config = SOFollowerRobotConfig(port=PORT, id=ROBOT_ID)
    robot = SO101NoGripper(config)
    robot.connect()

    try:
        print("[REAL] moving to home...")
        interpolate_to(robot, HOME_DEG)
        time.sleep(1)

        rows, cols = GRID_SHAPE
        test_cells = [
            (0, 0),
            (0, cols - 1),
            (rows - 1, 0),
            (rows - 1, cols - 1),
            (rows // 2, cols // 2),
        ]

        summary = {}
        for row, col in test_cells:
            print(f"\n[TEST] cell ({row}, {col})")
            errors = test_cell(sim.physics, robot, row, col, ORIGIN_XYZ, CELL_SIZE, SAFE_Z)
            summary[(row, col)] = errors

        print("\n" + "=" * 60)
        print("SUMMARY (first iter error -> final error)")
        print("=" * 60)
        for cell, errors in summary.items():
            if not errors:
                print(f"  {cell}: IK failed")
                continue
            first = errors[0][1] * 100
            last = errors[-1][1] * 100
            print(f"  {cell}: {first:.2f} cm -> {last:.2f} cm  ({len(errors)} iters)")

        print("\n[REAL] returning home...")
        interpolate_to(robot, HOME_DEG)
        time.sleep(1)

    finally:
        robot.disconnect()
        print("[REAL] disconnected")


if __name__ == "__main__":
    main()