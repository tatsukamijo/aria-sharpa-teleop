"""Visualize Aria hand tracking live in Rerun."""

import time

import rerun as rr
import typer

from aria_sharpa_teleop.aria_stream import AriaHandStream, Interface
from aria_sharpa_teleop.cli import Attach, BatchPeriod, DeviceIp, HostIp, Profile, StreamInterface

BONES = [
    [0, 2, 3, 4],
    [0, 5, 6, 7, 8],
    [0, 9, 10, 11, 12],
    [0, 13, 14, 15, 16],
    [0, 17, 18, 19, 20],
    [5, 9, 13, 17],
]
COLORS = {"left": (66, 133, 244), "right": (234, 67, 53)}


def main(
    profile: Profile = "profile9",
    interface: StreamInterface = Interface.usb,
    device_ip: DeviceIp = None,
    batch_period_ms: BatchPeriod = 100,
    host_ip: HostIp = None,
    attach: Attach = False,
    stale_s: float = typer.Option(0.3, help="Hide a hand after this long without updates (s)."),
) -> None:
    rr.init("aria_hand_tracking", spawn=True)
    rr.log("device", rr.ViewCoordinates.RDF, static=True)
    with AriaHandStream(profile, interface, device_ip, batch_period_ms, host_ip, attach) as aria:
        last_time = {side: None for side in COLORS}
        last_seen = {side: 0.0 for side in COLORS}
        visible = {side: False for side in COLORS}
        try:
            while True:
                now = time.monotonic()
                for side, color in COLORS.items():
                    obs = aria.latest(side)
                    if obs is None or obs.time_s == last_time[side]:
                        if visible[side] and now - last_seen[side] > stale_s:
                            rr.log(f"device/{side}", rr.Clear(recursive=True))
                            visible[side] = False
                        continue
                    last_time[side], last_seen[side], visible[side] = obs.time_s, now, True
                    rr.set_time("device_time", duration=obs.time_s)
                    keypoints = obs.keypoints
                    rr.log(f"device/{side}/keypoints", rr.Points3D(keypoints, radii=0.004, colors=color))
                    rr.log(f"device/{side}/bones", rr.LineStrips3D([keypoints[b] for b in BONES], radii=0.002, colors=color))
                    rr.log(f"confidence/{side}", rr.Scalars(obs.confidence))
                time.sleep(0.005)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    typer.run(main)
