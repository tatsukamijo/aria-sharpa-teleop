# aria-sharpa-teleop

Teleoperate a [Sharpa Wave](https://www.sharpa.com) dexterous hand with the on-device hand tracking of [Project Aria Gen 2](https://facebookresearch.github.io/projectaria_tools/gen2/) glasses.

```
Aria Gen 2 ──USB──▶ 21 hand keypoints (30 Hz) ──▶ vector retargeting ──▶ 22 joint targets ──▶ Sharpa Wave (admittance mode)
```

## Requirements

- Ubuntu 22.04 / 24.04, x86_64, [pixi](https://pixi.sh)
- [Sharpa Wave SDK](https://www.sharpa.com/pages/downloads) `.deb` (installs to `/opt/sharpa-wave-sdk`)
- Host on the hand's subnet (factory default: host `192.168.10.240/24`, left hand `192.168.10.10`, right hand `192.168.10.20`)
- Aria Gen 2 glasses paired with the Aria Companion App

```bash
pixi install
```

## Setup

**Aria glasses** (once per PC), with the glasses connected by USB:

```bash
pixi run aria-doctor   # udev rule, USB network and firewall ports for streaming (asks before each change)
pixi run aria-pair     # approve the request in the Companion App
pixi run aria-check    # prints hand tracking rate and confidence; move your hands in view
```

VPNs can block the USB stream; disconnect them if `aria-check` reports 0 Hz.

**Wireless**: USB gives the lowest latency. To stream over Wi-Fi instead, put the glasses on the same network as the PC (Companion App) and pass the interface to any Aria task:

```bash
pixi run teleop --interface wifi_sta                          # start over USB, then unplug
pixi run teleop --interface wifi_sta --device-ip <glasses-ip> # no USB at all
```

The glasses stream to this host's primary IP (override with `--host-ip`). Wi-Fi data is batched every `--batch-period-ms` (default 100 ms; Meta suggests 200 at room temperature, 400 when warm), which adds up to that much latency. The host must accept TCP on port 6768.

**Sharpa hand**: close Sharpa Pilot before running anything here, since only one control source can command the hand.

## Usage

| Task | Description |
|---|---|
| `pixi run teleop` | Teleoperate the connected hand (side detected automatically); press Enter to start/pause following |
| `pixi run aria-check` | Aria hand tracking status, no robot needed |
| `pixi run torque-monitor` | Hold the current pose and plot joint torques live (`--csv out.csv` to log) |
| `pixi run demo-wave` | Short finger-wave motion |
| `pixi run -e test test` | Retargeting tests, no hardware needed |

Add `--help` to any task for options.

## How it works

- **Tracking**: Aria Gen 2 tracks 21 landmarks per hand on-device from its SLAM cameras and streams them over USB. They are reordered to MANO order; Aria has no thumb CMC landmark, so the thumb MCP stands in for it.
- **Retargeting**: keypoints are rotated into the robot palm frame and matched to the [Sharpa Wave URDF](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) with [dex-retargeting](https://github.com/dexsuite/dex-retargeting)'s vector optimizer (wrist-to-fingertip plus per-phalanx vectors).
- **Control**: commands start from the hand's current pose, stay within the URDF joint limits and are rate-limited (`--max-speed`, default 1.5 rad/s). They are sent in admittance mode with reduced speed and current limits, so fingers yield on contact.
- **Tracking loss**: degenerate or low-confidence frames are ignored. After `--lost-after-s` without valid tracking the hand holds its pose; it follows again only after `--reacquire-s` of continuous valid tracking, moving to the new pose at the rate limit.

## Notes

- Joint torques are estimated from motor current by default. Thumb CMC and finger MCP joints (marked `*` in the torque plot) can use integrated torque sensors after force sensor calibration in Sharpa Pilot.
- Hands without fingertip tactile sensors are supported: tactile initialization is skipped unless `SharpaHand(tactile=True)`.
- `src/aria_sharpa_teleop/assets/sharpa_wave` contains the Sharpa Wave URDFs (Apache-2.0, see the license there) with visual and collision meshes removed.

## License

Apache-2.0, see [LICENSE](LICENSE). The bundled Sharpa Wave URDFs are Apache-2.0 by Sharpa Group (see `src/aria_sharpa_teleop/assets/sharpa_wave`).
