import os
import numpy as np
from dm_control import mujoco as dm_mujoco
from dm_control.utils import inverse_kinematics

MOTOR_NAMES  = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll"
    ]

HOME_DEG = {
    "shoulder_pan": 0.0, 
    "shoulder_lift": 0.0, 
    "elbow_flex": 0.0,
    "wrist_flex": 90.0, 
    "wrist_roll": 0.0
    }

class SO101Physics:
    """
    physiscs backend for lerobot SO-101 arm using MuJoCo/dm_control library

    dinamically modifies the MuJoCo scene by adding visual grid

    gives an interface for IK and FK
    -> essential for synch between logic grid space and 3D cartesian robot world
    """
    
    def __init__(
            self,
            xml_path,
            origin_xyz: tuple   = (0.135, -0.09, 0.03),
            grid_shape: tuple   = (7, 7),
            cell_size: float    = 0.03
            ):

        self.rows        = grid_shape[0]
        self.cols        = grid_shape[1]
        self.origin_xyz  = origin_xyz
        self.cell_size   = cell_size

        print(f"[SIMP]   loading scene from {xml_path}")
        print(f"[SIMP]   generating visual grid ({self.rows}, {self.cols})")

        # reading XML file -> will be modified before loading it
        with open(xml_path, 'r') as f:
            xml_string = f.read()

        # building grid site markers
        grid_xml = "\n"
        for r in range(self.rows):
            for c in range(self.cols):
                x = self.origin_xyz[0] + (c * self.cell_size)
                y = self.origin_xyz[1] + (r * self.cell_size)
                # printing actual position in space for ach cell for debug purposes
                #print(f"[SIMP] cell ({r},{c}) at X={x:.3f} Y={y:.3f}")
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

        puts robot into home position
        """
        self.physics.reset()
        
        for name, val_deg in HOME_DEG.items():
            rad = np.deg2rad(val_deg)
            self.physics.named.data.qpos[name] = rad
            self.physics.named.data.ctrl[name] = rad
            
        self.physics.forward()

    def _compute_ik(self, row, col, z_override):
        """
        computes 3D coords of target position
        computes IK -> finds target joint angles
        """

        # computing the worldspace (x, y, z) position of the target cell center
        x = self.origin_xyz[0] + (col * self.cell_size)
        y = self.origin_xyz[1] + (row * self.cell_size)
        z = z_override if z_override is not None else self.origin_xyz[2]

        # computing IK to find target joint angles
        return inverse_kinematics.qpos_from_site_pose(
            physics=self.physics,
            site_name='gripperframe',
            target_pos=[x, y, z],
            inplace=False # dm_control solves IK without modifying physics.data.qpos
        )
    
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

        # computing IK 
        ik_result = self._compute_ik(row, col, z_override)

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
    
    def get_ik_target_qpos(self, row, col, z_override=None):
        """
        computes IK without altering the simulation -> no step taken
        """

        ik_result = self._compute_ik(row, col, z_override)
        
        if not ik_result.success:
            return None

        # transforming result in deg
        target_deg = {}
        for i, name in enumerate(MOTOR_NAMES):
            rad = float(ik_result.qpos[i]) 
            target_deg[name] = float(np.rad2deg(rad))
            
        return target_deg

    def get_cell_from_qpos(self, qpos_deg_dict):
        """
        computes FK -> from qpos to discrete grid space
        """
        # 1. Imposta i giunti nel modello matematico MuJoCo
        for name in MOTOR_NAMES:
            self.physics.named.data.qpos[name] = np.deg2rad(qpos_deg_dict[name])
            
        # executing FK -> no steps taken
        self.physics.forward()
        
        # reading 3D EE cartesian coords
        pos = self.physics.named.data.site_xpos['gripperframe']
        
        # mapping (x, y) coords into grid env: (r, c)
        col = round((pos[0] - self.origin_xyz[0]) / self.cell_size)
        row = round((pos[1] - self.origin_xyz[1]) / self.cell_size)
        
        # clipping values to grid boundaries
        col = max(0, min(self.cols - 1, col))
        row = max(0, min(self.rows - 1, row))
        
        return int(row), int(col)