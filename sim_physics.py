import os
from dm_control import mujoco as dm_mujoco
from dm_control.utils import inverse_kinematics

class SO101Physics:
    """
    Physiscs backend for lerobot SO-101 arm using MuJoCo/dm_control library
    """
    
    def __init__(self, xml_path, origin_xyz, grid_shape, cell_size):
        """
        loads MuJoCo scene enanched with a copy of the defined grid
        initialized the physiscal simulation
        
        Args:
            xml_path:    path to the base MuJoCo scene XML
            origin_xyz:  (x, y, z) in metres of grid cell (0,0) in the robot worldframe
                         defines where the grid starts in space
            grid_shape:  (rows, cols) number of cells in each dimension
            cell_size:   side length of each cell in metres
        """

        self.rows        = grid_shape[0]
        self.cols        = grid_shape[1]
        self.origin_xyz  = origin_xyz
        self.cell_size   = cell_size

        print(f"[SIM]    loading scene from {xml_path}")
        print(f"[SIM]    generating visual grid ({self.rows}x{self.cols})")

        # reading XML file -> will be modified before loading it
        with open(xml_path, 'r') as f:
            xml_string = f.read()

        # building grid site markers
        grid_xml = "\n"
        for r in range(self.rows):
            for c in range(self.cols):
                x = self.origin_xyz[0] + (c * self.cell_size)
                y = self.origin_xyz[1] + (r * self.cell_size)
                #print(f"DEBUG: cell ({r},{c}) at X={x:.3f} Y={y:.3f}")
                z = 0.001 # hardcoded height (just above the ground level)
                rgba = "0.2 0.6 1.0 0.4" if (r + c) % 2 == 0 else "0.1 0.4 0.8 0.4"
                # flat cell index used as the site name -> matches the RL state index
                state_idx = r * self.cols + c
                grid_xml += f'    <site name="cell_{state_idx}" type="box" pos="{x:.3f} {y:.3f} {z:.3f}" size="0.014 0.014 0.001" rgba="{rgba}"/>\n'

        xml_string = xml_string.replace('</worldbody>', f'{grid_xml}</worldbody>')

        # writing modified temp file in the same folder as the original one
        model_folder = os.path.dirname(xml_path)
        temp_path = os.path.join(model_folder, "temp.xml")
        with open(temp_path, 'w') as f:
            f.write(xml_string)

        # loading physics simulation from the modified XML
        # compiles the model, allocates memory, and prepares the simulator
        self.physics = dm_mujoco.Physics.from_xml_path(temp_path)

    def reset(self):
        """
        resets the MuJoCo simulation to its initial state
        called by SimGridEnv.reset() at the start of every training episode
        """
        self.physics.reset()

    def move_to(self, row, col, z_override=None):
        """
        computes IK to move EE to grid cell (row, col)
        applies solution to simulation
 
        IK: 
            given wanted EE 3D coords finds the joint angles
            USING: dm_control -> solves IK iteratively using the Jacobian pseudoinverse method
 
        Args:
            row, col:    grid coordinates of the target cell
            z_override:  optional, uses this height instead of origin_xyz[2]
                         used by the real robot executor to move at a safer height
 
        Returns:
            True  if IK converged and the simulation was updated
            False if IK failed (cell out of reach or near a singularity)
        """

        # computing the worldspace (x, y, z) position of the target cell center
        x = self.origin_xyz[0] + (col * self.cell_size)
        y = self.origin_xyz[1] + (row * self.cell_size)
        z = z_override if z_override is not None else self.origin_xyz[2]

        # computing IK to find target joint angles
        ik_result = inverse_kinematics.qpos_from_site_pose(
            physics   = self.physics,
            site_name = 'gripperframe',
            target_pos= [x, y, z],
            inplace   = False # dm_control solves IK without modifying physics.data.qpos
        )

        # if IK did not converge -> do not move
        # SimGridEnv.step() will terminate ep
        if not ik_result.success:
            return False

        # sending target angles as ctrl signals
        self.physics.data.ctrl[:] = ik_result.qpos[:len(self.physics.data.ctrl)]

        # stepping simulation to allow robot to reach desired position
        for _ in range(300):
            self.physics.step()

        return True

    def forward_kinematics(self, qpos_dict_rad):
        """
        computes the EE cartesian position for a given joint configuration
        WITHOUT stepping the simulation and WITHOUT issuing any control
        command -> pure read, does not move anything, does not disturb
        the simulator's current state

        used to turn the REAL robot's encoder readings into a Cartesian
        position according to the kinematic model, so that reading can
        then be corrected via calibration.BilinearCorrection without ever
        commanding a corrective movement

        Args:
            qpos_dict_rad: dict {motor_name: angle_in_radians}, same keys as MOTOR_NAMES

        Returns:
            (x, y, z) EE position according to the kinematic model, at the given joint config
        """

        # saving current sim state so this read never disturbs it
        saved_qpos = self.physics.data.qpos.copy()

        for name, val in qpos_dict_rad.items():
            self.physics.named.data.qpos[name][0] = val

        # recomputes kinematics only (no integration, no ctrl, no dynamics)
        self.physics.forward()
        xyz = self.physics.named.data.site_xpos['gripperframe'].copy()

        # restoring sim state exactly as it was before this call
        self.physics.data.qpos[:] = saved_qpos
        self.physics.forward()

        return tuple(xyz)