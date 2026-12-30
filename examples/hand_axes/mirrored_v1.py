"""Correct the legacy [Y,Z,X] export once, before IK. No robot or SDK access."""
import numpy as np


def corrected_poses(old):
    # Change the recording's local axes once. The flange and ToolD stay fixed.
    old = np.asarray(old)
    if old.ndim != 4 or old.shape[1:] != (2, 4, 4) or not np.issubdtype(old.dtype, np.floating):
        raise ValueError("Expected floating-point poses (N, 2, 4, 4), left then right")
    if not np.isfinite(old).all():
        raise ValueError("Non-finite pose")
    result = old.copy()
    result[:, :, :3, 0] = old[:, :, :3, 1] * np.array([1., -1.])[:, None]
    result[:, :, :3, 1] = old[:, :, :3, 0] * np.array([-1., 1.])[:, None]
    return result
