"""Print Aria hand tracking rate and confidence once per second."""

import time

import typer

from aria_sharpa_teleop.aria_stream import AriaHandStream, Interface
from aria_sharpa_teleop.cli import Attach, BatchPeriod, DeviceIp, HostIp, Profile, StreamInterface


def main(
    profile: Profile = "profile9",
    interface: StreamInterface = Interface.usb,
    device_ip: DeviceIp = None,
    batch_period_ms: BatchPeriod = 100,
    host_ip: HostIp = None,
    attach: Attach = False,
) -> None:
    with AriaHandStream(profile, interface, device_ip, batch_period_ms, host_ip, attach) as aria:
        previous = dict(aria.counts)
        try:
            while True:
                time.sleep(1.0)
                status = []
                for side in ("left", "right"):
                    obs = aria.latest(side)
                    rate = aria.counts[side] - previous[side]
                    status.append(f"{side}: {rate:2d} Hz" + (f", conf {obs.confidence:.2f}" if obs and rate else ""))
                previous = dict(aria.counts)
                print(" | ".join(status), flush=True)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    typer.run(main)
