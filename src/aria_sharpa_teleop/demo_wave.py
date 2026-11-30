"""Wave the fingers through a small sinusoidal motion in admittance mode."""

import time

import numpy as np
import typer

from aria_sharpa_teleop.hand import NUM_JOINTS, AdmittanceParams, SharpaHand

RANGE_DEG = np.array([
    (0, 50), (0, 10), (0, 30), (0, 10), (0, 40),
    (0, 20), (0, 0), (0, 20), (0, 20),
    (0, 20), (0, 0), (0, 20), (0, 20),
    (0, 20), (0, 0), (0, 20), (0, 20),
    (0, 0), (0, 20), (0, 0), (0, 20), (0, 20),
])


def main(
    cycles: int = typer.Option(3, help="Number of 1 s wave cycles."),
    serial: str | None = typer.Option(None, help="Hand serial number (default: first found)."),
    rate_hz: float = typer.Option(100.0, help="Command rate (Hz)."),
) -> None:
    lo, hi = np.radians(RANGE_DEG).T
    mid, amp = (lo + hi) / 2, (hi - lo) / 2
    with SharpaHand(serial) as hand:
        hand.start_admittance(AdmittanceParams())
        hand.command(np.zeros(NUM_JOINTS))
        time.sleep(1.0)
        try:
            for phase in np.linspace(0, 2 * np.pi * cycles, int(rate_hz * cycles), endpoint=False):
                hand.command(mid + amp * np.sin(phase))
                time.sleep(1 / rate_hz)
        finally:
            hand.command(np.zeros(NUM_JOINTS))
            time.sleep(1.0)


if __name__ == "__main__":
    typer.run(main)
