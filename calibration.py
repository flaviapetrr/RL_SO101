"""
bilinear Cartesian correction map for the real SO-101 arm

purpose:
    corrects the model's FK-computed end-effector position (blind to
    encoder/zero offsets, kinematic geometry mismatch, gravity sag) into
    a best estimate of the TRUE physical position, WITHOUT commanding
    any corrective movement -> used as a read-time correction only

    it is fit from a sparse regular subgrid of physically measured
    points (see calibrate_workspace.py) and bilinearly interpolated to
    every other cell of the RL grid
"""

import numpy as np
from scipy.interpolate import RegularGridInterpolator


class BilinearCorrection:
    def __init__(self):
        self._interp_x   = None
        self._interp_y   = None
        self._interp_z   = None
        self._rows_coord = None
        self._cols_coord = None

    def fit(self, calib_rows, calib_cols, commanded_xyz, actual_xyz):
        """
        Args:
            calib_rows:     1D sorted array of row grid-coords used for calibration, e.g. [0, 3, 6]
            calib_cols:     1D sorted array of col grid-coords used for calibration, e.g. [0, 3, 6]
            commanded_xyz:  array (len(calib_rows), len(calib_cols), 3) -> FK on commanded joint angles
            actual_xyz:     array (len(calib_rows), len(calib_cols), 3) -> FK on physically-corrected joint angles

        Fits correction(row, col) = actual_xyz - commanded_xyz, bilinearly interpolated
        """

        correction = np.asarray(actual_xyz) - np.asarray(commanded_xyz)  # (n_rows, n_cols, 3)

        self._rows_coord = np.asarray(calib_rows, dtype=float)
        self._cols_coord = np.asarray(calib_cols, dtype=float)

        # fill_value=None -> linear extrapolation for cells outside the
        # calibration subgrid (e.g. if calib points don't reach the very edge)
        self._interp_x = RegularGridInterpolator(
            (self._rows_coord, self._cols_coord), correction[:, :, 0],
            bounds_error=False, fill_value=None
        )
        self._interp_y = RegularGridInterpolator(
            (self._rows_coord, self._cols_coord), correction[:, :, 1],
            bounds_error=False, fill_value=None
        )
        self._interp_z = RegularGridInterpolator(
            (self._rows_coord, self._cols_coord), correction[:, :, 2],
            bounds_error=False, fill_value=None
        )

    def correct(self, row, col, model_xyz):
        """
        applies the measured correction to a model-computed (FK) position
        does NOT move the robot - pure read-time correction

        Args:
            row, col:   grid coords to query the correction at (float ok)
            model_xyz:  (x, y, z) as computed by SO101Physics.forward_kinematics()
                        from the REAL robot's current joint angles

        Returns:
            (x, y, z) best estimate of the TRUE physical EE position
        """

        if self._interp_x is None:
            raise RuntimeError("calibration not loaded/fit yet - call fit() or load()")

        pt = np.array([[row, col]])
        dx = float(self._interp_x(pt)[0])
        dy = float(self._interp_y(pt)[0])
        dz = float(self._interp_z(pt)[0])

        x, y, z = model_xyz
        return (x + dx, y + dy, z + dz)

    def save(self, path):
        """saves the fitted correction grid to a .npz file"""

        np.savez(
            path,
            rows=self._rows_coord,
            cols=self._cols_coord,
            corr_x=self._interp_x.values,
            corr_y=self._interp_y.values,
            corr_z=self._interp_z.values,
        )
        print(f"[CALIB]  saved correction map to {path}")

    def load(self, path):
        """loads a previously saved correction map -> returns self for chaining"""

        data = np.load(path)
        self._rows_coord = data["rows"]
        self._cols_coord = data["cols"]

        self._interp_x = RegularGridInterpolator((self._rows_coord, self._cols_coord), data["corr_x"], bounds_error=False, fill_value=None)
        self._interp_y = RegularGridInterpolator((self._rows_coord, self._cols_coord), data["corr_y"], bounds_error=False, fill_value=None)
        self._interp_z = RegularGridInterpolator((self._rows_coord, self._cols_coord), data["corr_z"], bounds_error=False, fill_value=None)

        print(f"[CALIB]  loaded correction map from {path}")
        return self
