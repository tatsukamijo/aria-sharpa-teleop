"""Drive a Sharpa Wave hand from Aria Gen 2 hand tracking."""

import sys
import threading
import time

import numpy as np
import typer

from aria_sharpa_teleop.aria_stream import AriaHandStream, HandObservation, Interface
from aria_sharpa_teleop.cli import Attach, BatchPeriod, DeviceIp, HostIp, Profile, StreamInterface
from aria_sharpa_teleop.hand import AdmittanceParams, SharpaHand
from aria_sharpa_teleop.retarget import HandRetargeter


class SafeFollower:
    """Turns hand observations into rate-limited joint commands.

    - Commands start at `q0`, stay within the joint limits and move at most `max_speed`.
    - The hand only follows while `engaged`; otherwise it holds its pose.
    - Tracking is lost after `lost_after_s` without a valid, confident frame: the hand holds its pose.
    - Tracking is found after `reacquire_s` of continuous valid frames: the optimizer restarts
      from the current command and the hand moves to the new pose at the rate limit.
    """

    def __init__(
        self,
        retarget: HandRetargeter,
        q0: np.ndarray,
        max_speed: float = 1.5,
        min_confidence: float = 0.8,
        lost_after_s: float = 0.3,
        reacquire_s: float = 0.5,
    ):
        self.retarget = retarget
        self.max_speed = max_speed
        self.min_confidence = min_confidence
        self.lost_after_s = lost_after_s
        self.reacquire_s = reacquire_s
        self.command = np.clip(q0, *retarget.joint_limits.T)
        self.target = self.command.copy()
        self.tracking = False
        self.engaged = False
        self._last_frame = None
        self._last_valid = self._valid_since = -np.inf

    def set_engaged(self, engaged: bool) -> None:
        if engaged and not self.engaged:
            self.retarget.reset(self.command)
        self.engaged = engaged
        self.target = self.command.copy()

    def step(self, now: float, dt: float, obs: HandObservation | None) -> str | None:
        """Advance by dt; returns "lost" or "found" on a tracking transition."""
        if obs is not None and obs.time_s != self._last_frame:
            self._last_frame = obs.time_s
            q = self.retarget(obs.keypoints) if obs.confidence >= self.min_confidence else None
            if q is not None:
                if now - self._last_valid > self.lost_after_s:
                    self._valid_since = now
                self._last_valid = now
                if self.tracking and self.engaged:
                    self.target = q

        event = None
        if self.tracking and now - self._last_valid > self.lost_after_s:
            self.tracking, event = False, "lost"
            self.target = self.command.copy()
        elif not self.tracking and self._last_valid == now and now - self._valid_since >= self.reacquire_s:
            self.tracking, event = True, "found"
            self.retarget.reset(self.command)

        max_step = self.max_speed * dt
        self.command = self.command + np.clip(self.target - self.command, -max_step, max_step)
        return event


def main(
    serial: str | None = typer.Option(None, help="Hand serial number (default: first found)."),
    profile: Profile = "profile9",
    interface: StreamInterface = Interface.usb,
    device_ip: DeviceIp = None,
    batch_period_ms: BatchPeriod = 100,
    host_ip: HostIp = None,
    attach: Attach = False,
    min_confidence: float = typer.Option(0.8, help="Ignore hand tracking below this confidence."),
    max_speed: float = typer.Option(1.5, help="Joint speed limit on commands (rad/s)."),
    lost_after_s: float = typer.Option(0.3, help="Hold the pose after this long without valid tracking (s)."),
    reacquire_s: float = typer.Option(0.5, help="Continuous valid tracking required to follow again (s)."),
    rate_hz: float = typer.Option(100.0, help="Command rate (Hz)."),
    scaling: float = typer.Option(1.0, help="Human-to-robot hand size scaling."),
    smoothing: float = typer.Option(0.5, help="Low-pass alpha on joint targets (1 = no smoothing)."),
    stiffness_coeff: float = typer.Option(0.5, help="Admittance stiffness multiplier."),
) -> None:
    dt = 1.0 / rate_hz
    with SharpaHand(serial) as hand:
        retarget = HandRetargeter(hand.side, scaling, smoothing)
        with AriaHandStream(profile, interface, device_ip, batch_period_ms, host_ip, attach) as aria:
            hand.start_admittance(AdmittanceParams(stiffness_coeff=stiffness_coeff))
            follower = SafeFollower(retarget, hand.position(), max_speed, min_confidence, lost_after_s, reacquire_s)
            toggle = threading.Event()
            threading.Thread(target=lambda: [toggle.set() for _ in sys.stdin], daemon=True).start()
            print(f"Connected to {hand.side} hand {hand.serial}. Press Enter to start/pause following, Ctrl+C to quit.")
            try:
                while True:
                    now = time.monotonic()
                    if toggle.is_set():
                        toggle.clear()
                        follower.set_engaged(not follower.engaged)
                        print("Following." if follower.engaged else "Paused: holding pose.")
                    event = follower.step(now, dt, aria.latest(hand.side))
                    if event:
                        print(f"Tracking {event}.")
                    hand.command(follower.command)
                    time.sleep(max(0.0, dt - (time.monotonic() - now)))
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    typer.run(main)
