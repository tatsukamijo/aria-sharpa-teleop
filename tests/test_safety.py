import numpy as np
import pytest

from aria_sharpa_teleop.aria_stream import HandObservation
from aria_sharpa_teleop.retarget import HandRetargeter, valid_keypoints
from aria_sharpa_teleop.teleop import SafeFollower

DT = 0.01
FRAME_PERIOD = 1 / 30


@pytest.fixture(scope="module")
def retarget():
    return HandRetargeter("right")


@pytest.fixture(scope="module")
def poses(retarget):
    return {
        "open": retarget.robot_keypoints(np.zeros(22)),
        "fist": retarget.robot_keypoints(retarget.joint_limits[:, 1] * 0.8),
    }


def run(follower, keypoints, duration_s, start_s=0.0, confidence=1.0):
    """Stream `keypoints` (None = not tracked) at 30 Hz; returns per-step commands and events."""
    commands, events = [], []
    for k in range(round(duration_s / DT)):
        t = start_s + k * DT
        obs = None if keypoints is None else HandObservation(np.floor(t / FRAME_PERIOD) * FRAME_PERIOD, confidence, keypoints)
        events.append(follower.step(t, DT, obs))
        commands.append(follower.command.copy())
    return np.array(commands), events


def max_step(start, commands):
    return np.abs(np.diff(np.vstack([start, commands]), axis=0)).max()


def test_rejects_degenerate_keypoints(retarget, poses):
    collapsed_palm = poses["open"].copy()
    collapsed_palm[[5, 9, 17]] = collapsed_palm[0]
    assert valid_keypoints(poses["open"])
    for bad in (np.zeros((21, 3)), np.full((21, 3), np.nan), collapsed_palm):
        assert not valid_keypoints(bad)
        assert retarget(bad) is None


def engaged_follower(retarget, **kwargs):
    follower = SafeFollower(retarget, np.zeros(22), **kwargs)
    follower.set_engaged(True)
    return follower


def test_waits_for_stable_tracking_then_follows_at_rate_limit(retarget, poses):
    follower = engaged_follower(retarget)
    commands, events = run(follower, poses["fist"], 3.0)

    assert events.count("found") == 1
    assert np.allclose(commands[: round(follower.reacquire_s / DT) - 1], 0.0)
    assert max_step(np.zeros(22), commands) <= follower.max_speed * DT + 1e-9
    lower, upper = retarget.joint_limits.T
    assert ((commands >= lower - 1e-9) & (commands <= upper + 1e-9)).all()


def test_holds_when_lost_and_ramps_when_found(retarget, poses):
    follower = engaged_follower(retarget)
    run(follower, poses["open"], 2.0)
    assert follower.tracking
    held = follower.command.copy()

    commands, events = run(follower, None, 1.0, start_s=2.0)
    assert events.count("lost") == 1
    assert np.allclose(commands, held, atol=follower.max_speed * follower.lost_after_s)

    held = follower.command.copy()
    commands, events = run(follower, poses["fist"], 3.0, start_s=3.0)
    assert events.count("found") == 1
    assert np.allclose(commands[: round(follower.reacquire_s / DT) - 1], held)
    assert max_step(held, commands) <= follower.max_speed * DT + 1e-9


def test_ignores_low_confidence(retarget, poses):
    follower = engaged_follower(retarget, min_confidence=0.8)
    commands, _ = run(follower, poses["fist"], 3.0, confidence=0.5)
    assert not follower.tracking
    assert np.allclose(commands, 0.0)


def test_moves_only_while_engaged(retarget, poses):
    follower = SafeFollower(retarget, np.zeros(22))
    commands, events = run(follower, poses["fist"], 2.0)
    assert events.count("found") == 1
    assert np.allclose(commands, 0.0)

    follower.set_engaged(True)
    commands, _ = run(follower, poses["fist"], 2.0, start_s=2.0)
    assert max_step(np.zeros(22), commands) <= follower.max_speed * DT + 1e-9
    assert not np.allclose(commands[-1], 0.0)

    follower.set_engaged(False)
    held = follower.command.copy()
    commands, _ = run(follower, poses["open"], 2.0, start_s=4.0)
    assert np.allclose(commands, held)
