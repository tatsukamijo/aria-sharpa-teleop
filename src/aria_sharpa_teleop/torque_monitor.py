"""Hold the current pose in admittance mode and plot joint torques live."""

import csv
import threading
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import typer
from matplotlib.animation import FuncAnimation

from aria_sharpa_teleop.hand import (
    FINGERS,
    JOINT_NAMES,
    TORQUE_SENSOR_JOINTS,
    AdmittanceParams,
    JointState,
    SharpaHand,
)


class StateLogger(threading.Thread):
    def __init__(self, hand: SharpaHand, window_s: float, csv_path: Path | None):
        super().__init__(daemon=True)
        self.hand = hand
        self.csv_path = csv_path
        self.times: deque[float] = deque(maxlen=int(window_s * 600))
        self.torques: deque[np.ndarray] = deque(maxlen=int(window_s * 600))
        self.lock = threading.Lock()
        self.stopped = threading.Event()

    def run(self) -> None:
        with ExitStack() as stack:
            writer = None
            if self.csv_path:
                writer = csv.writer(stack.enter_context(open(self.csv_path, "w", newline="")))
                writer.writerow(["t"] + [f"{k}_{n}" for k in ("q", "dq", "tau") for n in JOINT_NAMES])
            t0 = None
            while not self.stopped.is_set():
                state = self.hand.read_state()
                if state is None:
                    time.sleep(0.0005)
                    continue
                if t0 is None:
                    t0 = state.time_s
                t = state.time_s - t0
                self._append(t, state)
                if writer:
                    writer.writerow([t, *state.position, *state.velocity, *state.torque])

    def _append(self, t: float, state: JointState) -> None:
        with self.lock:
            self.times.append(t)
            self.torques.append(state.torque)

    def snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        with self.lock:
            return np.asarray(self.times), np.asarray(self.torques)


def plot_live(logger: StateLogger, window_s: float) -> None:
    fig, axes = plt.subplots(len(FINGERS), 1, figsize=(9, 9), sharex=True)
    lines = {}
    for ax, (finger, joints) in zip(axes, FINGERS.items()):
        for j in joints:
            label = JOINT_NAMES[j].removeprefix(f"{finger}_") + ("*" if j in TORQUE_SENSOR_JOINTS else "")
            (lines[j],) = ax.plot([], [], lw=1.0, label=label)
        ax.set_title(finger.capitalize(), loc="left", fontsize=10)
        ax.set_ylabel("Torque (N·m)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", ncol=len(joints), fontsize=7, framealpha=0.95)
    axes[-1].set_xlabel("Time (s)")
    rate_text = fig.text(0.99, 0.995, "", ha="right", va="top", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.98))

    def update(_):
        t, tau = logger.snapshot()
        if len(t) < 2:
            return
        keep = t >= t[-1] - window_s
        t, tau = t[keep], tau[keep]
        for j, line in lines.items():
            line.set_data(t, tau[:, j])
        for ax, joints in zip(axes, FINGERS.values()):
            y = tau[:, list(joints)]
            pad = max(0.05, 0.1 * np.ptp(y))
            ax.set_ylim(y.min() - pad, y.max() + pad)
        axes[-1].set_xlim(max(0.0, t[-1] - window_s), max(window_s, t[-1]))
        rate_text.set_text(f"{1.0 / np.diff(t[-200:]).mean():.0f} Hz")

    _anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)
    plt.show()


def main(
    window: float = typer.Option(10.0, help="Plot window (s)."),
    csv_path: Path | None = typer.Option(None, "--csv", help="Log joint states to CSV."),
    serial: str | None = typer.Option(None, help="Hand serial number (default: first found)."),
    stiffness_coeff: float = typer.Option(0.5, help="Admittance stiffness multiplier."),
    speed_coeff: float = typer.Option(0.3, help="Joint speed limit (fraction of max)."),
    current_coeff: float = typer.Option(0.6, help="Motor current limit (fraction of max)."),
) -> None:
    with SharpaHand(serial) as hand:
        hand.start_admittance(AdmittanceParams(stiffness_coeff=stiffness_coeff), speed_coeff, current_coeff)
        logger = StateLogger(hand, window, csv_path)
        logger.start()
        try:
            plot_live(logger, window)
        finally:
            logger.stopped.set()
            logger.join(timeout=2.0)


if __name__ == "__main__":
    typer.run(main)
