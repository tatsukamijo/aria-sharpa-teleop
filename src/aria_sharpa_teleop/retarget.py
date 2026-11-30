"""Retarget 21 MANO-ordered hand keypoints to Sharpa Wave joint angles."""

from importlib.resources import files
from typing import Literal

import numpy as np
from dex_retargeting.retargeting_config import RetargetingConfig

from aria_sharpa_teleop.hand import JOINT_NAMES

Side = Literal["left", "right"]

URDF_DIR = files("aria_sharpa_teleop") / "assets" / "sharpa_wave"

# Robot link at each MANO keypoint (0 wrist, 1-4 thumb, 5-8 index, ..., 17-20 pinky).
KEYPOINT_LINKS = {
    0: "hand_C_MC",
    1: "thumb_MC", 2: "thumb_PP", 3: "thumb_DP", 4: "thumb_fingertip",
    5: "index_PP", 6: "index_MP", 7: "index_DP", 8: "index_fingertip",
    9: "middle_PP", 10: "middle_MP", 11: "middle_DP", 12: "middle_fingertip",
    13: "ring_PP", 14: "ring_MP", 15: "ring_DP", 16: "ring_fingertip",
    17: "pinky_PP", 18: "pinky_MP", 19: "pinky_DP", 20: "pinky_fingertip",
}

# (origin, task) keypoint pairs matched between human and robot.
# Thumb CMC is not tracked by Aria, so the thumb chain starts at its MCP (2).
VECTORS = [
    (0, 4), (0, 8), (0, 12), (0, 16), (0, 20),
    (0, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]

PALM_KEYPOINTS = [0, 5, 9, 17]
MIN_PALM_SPAN_M = 0.02


def palm_frame(wrist: np.ndarray, index_mcp: np.ndarray, middle_mcp: np.ndarray, pinky_mcp: np.ndarray) -> np.ndarray:
    """Rotation whose columns are the palm axes: x normal, y toward the index side, z toward the fingers."""
    z = middle_mcp - wrist
    z /= np.linalg.norm(z)
    y = index_mcp - pinky_mcp
    y -= y.dot(z) * z
    y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


class HandRetargeter:
    def __init__(self, side: Side, scaling: float = 1.0, low_pass_alpha: float = 0.5):
        self.side = side
        origins, tasks = zip(*VECTORS)
        config = RetargetingConfig.from_dict({
            "type": "vector",
            "urdf_path": str(URDF_DIR / f"{side}_sharpa_wave.urdf"),
            "target_origin_link_names": [f"{side}_{KEYPOINT_LINKS[i]}" for i in origins],
            "target_task_link_names": [f"{side}_{KEYPOINT_LINKS[i]}" for i in tasks],
            "target_link_human_indices": [list(origins), list(tasks)],
            "scaling_factor": scaling,
            "low_pass_alpha": low_pass_alpha,
        })
        self._retargeting = config.build()
        self._origins = np.array(origins)
        self._tasks = np.array(tasks)
        self._joint_order = [self._retargeting.joint_names.index(urdf_joint_name(side, n)) for n in JOINT_NAMES]
        self._robot_palm = palm_frame(*self.robot_keypoints(np.zeros(len(JOINT_NAMES)))[PALM_KEYPOINTS])

    @property
    def joint_limits(self) -> np.ndarray:
        """(22, 2) lower/upper joint limits in Sharpa SDK order."""
        return self._retargeting.joint_limits[self._joint_order]

    def robot_keypoints(self, q: np.ndarray) -> np.ndarray:
        """Robot link positions at joint angles q (Sharpa SDK order), in MANO keypoint order."""
        robot = self._retargeting.optimizer.robot
        q_urdf = np.empty(robot.dof)
        q_urdf[self._joint_order] = q
        robot.compute_forward_kinematics(q_urdf)
        return np.stack([
            robot.get_link_pose(robot.get_link_index(f"{self.side}_{KEYPOINT_LINKS[i]}"))[:3, 3]
            for i in range(len(KEYPOINT_LINKS))
        ])

    def __call__(self, keypoints: np.ndarray) -> np.ndarray | None:
        """Joint angles (rad, Sharpa SDK order) for (21, 3) MANO-ordered keypoints in any frame.

        Returns None if the keypoints are degenerate.
        """
        if not valid_keypoints(keypoints):
            return None
        points = keypoints - keypoints[0]
        points = points @ palm_frame(*keypoints[PALM_KEYPOINTS]) @ self._robot_palm.T
        q = self._retargeting.retarget(points[self._tasks] - points[self._origins])[self._joint_order]
        if not np.isfinite(q).all():
            return None
        return np.clip(q, *self.joint_limits.T)

    def reset(self, q: np.ndarray | None = None) -> None:
        """Restart filtering and warm-start the optimizer from joint angles q (Sharpa SDK order)."""
        self._retargeting.reset()
        if self._retargeting.filter is not None:
            self._retargeting.filter.reset()
        if q is not None:
            q_urdf = np.empty(len(q))
            q_urdf[self._joint_order] = q
            self._retargeting.set_qpos(q_urdf)


def valid_keypoints(keypoints: np.ndarray) -> bool:
    """Finite keypoints with a non-degenerate palm."""
    if keypoints.shape != (21, 3) or not np.isfinite(keypoints).all():
        return False
    wrist, index_mcp, middle_mcp, pinky_mcp = keypoints[PALM_KEYPOINTS]
    return min(np.linalg.norm(middle_mcp - wrist), np.linalg.norm(index_mcp - pinky_mcp)) > MIN_PALM_SPAN_M


def urdf_joint_name(side: Side, joint: str) -> str:
    finger, rest = joint.split("_", 1)
    return f"{side}_{finger}_{rest.upper()}"
