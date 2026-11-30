import json
import time
from dataclasses import dataclass, field

import numpy as np
from sharpa import ControlMode, ControlSource, HandSide, SharpaWaveManager

JOINT_NAMES = [
    "thumb_cmc_fe", "thumb_cmc_aa", "thumb_mcp_fe", "thumb_mcp_aa", "thumb_ip",
    "index_mcp_fe", "index_mcp_aa", "index_pip", "index_dip",
    "middle_mcp_fe", "middle_mcp_aa", "middle_pip", "middle_dip",
    "ring_mcp_fe", "ring_mcp_aa", "ring_pip", "ring_dip",
    "pinky_cmc", "pinky_mcp_fe", "pinky_mcp_aa", "pinky_pip", "pinky_dip",
]
NUM_JOINTS = len(JOINT_NAMES)
FINGERS = {
    "thumb": range(0, 5),
    "index": range(5, 9),
    "middle": range(9, 13),
    "ring": range(13, 17),
    "pinky": range(17, 22),
}
TORQUE_SENSOR_JOINTS = (0, 1, 5, 6, 9, 10, 13, 14, 18, 19)


@dataclass
class AdmittanceParams:
    stiffness_coeff: float = 0.5
    stiffness: list[float] = field(default_factory=lambda: [
        3.6, 3.6, 2.4, 2.4, 2.4, 3.6, 3.6, 2.4, 0.8, 3.6, 3.6,
        2.4, 0.8, 3.6, 3.6, 2.4, 0.8, 3.6, 3.6, 3.6, 2.4, 0.8,
    ])
    mass: list[float] = field(default_factory=lambda: [0.001] * NUM_JOINTS)
    damping: list[float] = field(default_factory=lambda: [
        0.25, 0.25, 0.25, 0.25, 0.15, 0.25, 0.25, 0.15, 0.05, 0.25, 0.25,
        0.15, 0.05, 0.25, 0.25, 0.15, 0.05, 0.25, 0.25, 0.25, 0.15, 0.05,
    ])
    torque_threshold: list[float] = field(default_factory=lambda: [
        0.8, 1.0, 0.5, 1.0, 0.08, 0.5, 1.0, 0.08, 0.08, 0.5, 1.0,
        0.08, 0.08, 0.5, 1.0, 0.08, 0.08, 0.24, 0.5, 1.0, 0.08, 0.08,
    ])

    def to_json(self) -> str:
        return json.dumps(self.__dict__)


@dataclass
class JointState:
    time_s: float
    position: np.ndarray
    velocity: np.ndarray
    torque: np.ndarray


def _check(error, action: str) -> None:
    if error.code != 0:
        raise RuntimeError(f"Failed to {action}: {error.message}")


class SharpaHand:
    """Sharpa Wave hand driven through the SDK in admittance mode."""

    def __init__(self, serial: str | None = None, tactile: bool = False, timeout_s: float = 10.0):
        self._manager = SharpaWaveManager.get_instance()
        self.serial = self._discover(serial, timeout_s)
        self._wave = self._manager.connect(self.serial, not tactile)
        self.side = "left" if self._wave.get_device_info().hand_side == HandSide.LEFT else "right"
        self._last_sequence = None

    def _discover(self, serial: str | None, timeout_s: float) -> str:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            found = list(self._manager.get_all_device_sn())
            if serial in found or (serial is None and found):
                return serial or found[0]
            time.sleep(0.5)
        raise RuntimeError(f"Sharpa hand {serial or ''} not found within {timeout_s:.0f} s")

    def start_admittance(
        self,
        params: AdmittanceParams | None = None,
        speed_coeff: float = 0.3,
        current_coeff: float = 0.6,
    ) -> None:
        _check(self._wave.set_control_mode(ControlMode.ADMITTANCE), "set control mode")
        _check(self._wave.set_parameter((params or AdmittanceParams()).to_json()), "set admittance parameters")
        _check(self._wave.set_speed_coeff(speed_coeff), "set speed coefficient")
        _check(self._wave.set_current_coeff(current_coeff), "set current coefficient")
        _check(self._wave.set_control_source(ControlSource.SDK), "set control source")
        self._wave.start()
        self.command(self.position())

    def position(self) -> np.ndarray:
        error, q = self._wave.get_joint_position_rad()
        _check(error, "read joint position")
        return np.asarray(q)

    def command(self, q: np.ndarray, interpolate: bool = True) -> None:
        _check(self._wave.set_joint_position(list(map(float, q)), interpolate), "command joint position")

    def read_state(self) -> JointState | None:
        """Latest joint state, or None if no new packet arrived since the last call."""
        s = self._wave.get_states()
        if len(s.torques) != NUM_JOINTS or s.sequence == self._last_sequence:
            return None
        self._last_sequence = s.sequence
        return JointState(
            time_s=s.host_recv_time_us * 1e-6,
            position=np.asarray(s.angles),
            velocity=np.asarray(s.velocities),
            torque=np.asarray(s.torques),
        )

    def close(self) -> None:
        self._wave.stop()
        self._manager.disconnect_all()

    def __enter__(self) -> "SharpaHand":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
