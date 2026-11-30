"""Live hand tracking from Project Aria Gen 2 glasses."""

import socket
import threading
from dataclasses import dataclass
from enum import Enum

import aria.sdk_gen2 as sdk_gen2
import aria.stream_receiver as stream_receiver
import numpy as np
from projectaria_tools.core.mps import hand_tracking

from aria_sharpa_teleop.retarget import Side

# Aria landmark index for each MANO keypoint. Aria has no thumb CMC, so its MCP stands in.
ARIA_TO_MANO = np.array([5, 6, 6, 7, 0, 8, 9, 10, 1, 11, 12, 13, 2, 14, 15, 16, 3, 17, 18, 19, 4])


class Interface(str, Enum):
    usb = "usb"
    wifi_sta = "wifi_sta"
    wifi_sap = "wifi_sap"


STREAMING_INTERFACES = {
    Interface.usb: sdk_gen2.StreamingInterface.USB_NCM,
    Interface.wifi_sta: sdk_gen2.StreamingInterface.WIFI_STA,
    Interface.wifi_sap: sdk_gen2.StreamingInterface.WIFI_SAP,
}


@dataclass
class HandObservation:
    time_s: float
    confidence: float
    keypoints: np.ndarray


class AriaHandStream:
    """Streams on-device hand tracking from Aria Gen 2 and keeps the latest result per hand.

    Over Wi-Fi, the glasses send data to `host_ip` (default: this host's primary address), batched every
    `batch_period_ms`, which bounds the added latency. Pass `device_ip` to control the glasses over Wi-Fi
    too; otherwise they are controlled over USB and keep streaming after the cable is unplugged.
    With `attach`, the glasses are not controlled and an already running stream is received.
    """

    def __init__(
        self,
        profile: str = "profile9",
        interface: Interface = Interface.usb,
        device_ip: str | None = None,
        batch_period_ms: int = 100,
        host_ip: str | None = None,
        attach: bool = False,
        port: int = 6768,
    ):
        self._latest: dict[Side, HandObservation] = {}
        self.counts: dict[Side, int] = {"left": 0, "right": 0}
        self._lock = threading.Lock()
        self._wireless = interface != Interface.usb
        self._device = None
        if not attach:
            self._start_device(profile, interface, device_ip, batch_period_ms, host_ip, port)
        try:
            self._start_receiver(port)
        except Exception:
            self._stop_device()
            raise

    def _start_device(
        self, profile: str, interface: Interface, device_ip: str | None, batch_period_ms: int, host_ip: str | None, port: int
    ) -> None:
        self._client = sdk_gen2.DeviceClient()
        self._client.set_client_config(sdk_gen2.DeviceClientConfig())
        self._device = self._client.connect(sdk_gen2.DeviceTarget(ip=device_ip or ""))
        config = sdk_gen2.HttpStreamingConfig()
        config.profile_name = profile
        config.streaming_interface = STREAMING_INTERFACES[interface]
        if self._wireless:
            config.batch_period_ms = batch_period_ms
            config.keep_streaming_on_disconnection = True
            config.advanced_config.endpoint.url = f"https://{host_ip or primary_ip()}:{port}"
        self._device.set_streaming_config(config)
        try:
            self._device.start_streaming()
        except RuntimeError:
            self._device.stop_streaming()
            self._device.start_streaming()

    def _start_receiver(self, port: int) -> None:
        config = sdk_gen2.HttpServerConfig()
        config.address = "0.0.0.0"
        config.port = port
        self._receiver = stream_receiver.StreamReceiver(enable_image_decoding=False)
        self._receiver.set_server_config(config)
        self._receiver.set_hand_pose_queue_size(1)
        self._receiver.register_hand_pose_callback(self._on_hand_pose)
        self._receiver.start_server()

    def _stop_device(self) -> None:
        if self._device is None:
            return
        try:
            self._device.stop_streaming()
        except RuntimeError:
            if not self._wireless:
                raise

    def _on_hand_pose(self, result: hand_tracking.HandTrackingResult) -> None:
        t = result.tracking_timestamp.total_seconds()
        for side, hand in (("left", result.left_hand), ("right", result.right_hand)):
            if hand is None or hand.landmark_positions_device is None:
                continue
            landmarks = np.asarray(hand.landmark_positions_device)
            if not np.linalg.norm(landmarks, axis=1).all():
                continue
            keypoints = landmarks[ARIA_TO_MANO]
            with self._lock:
                self._latest[side] = HandObservation(t, hand.confidence, keypoints)
                self.counts[side] += 1

    def latest(self, side: Side) -> HandObservation | None:
        with self._lock:
            return self._latest.get(side)

    def close(self) -> None:
        self._receiver.stop_server()
        self._stop_device()

    def __enter__(self) -> "AriaHandStream":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def primary_ip() -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("1.1.1.1", 80))
        return s.getsockname()[0]
