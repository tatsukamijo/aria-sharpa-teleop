from typing import Annotated

import typer

from aria_sharpa_teleop.aria_stream import Interface

Profile = Annotated[str, typer.Option(help="Aria streaming profile.")]
StreamInterface = Annotated[Interface, typer.Option(help="usb, wifi_sta (shared network) or wifi_sap (glasses hotspot).")]
DeviceIp = Annotated[str | None, typer.Option(help="Glasses IP to control them over Wi-Fi instead of USB.")]
BatchPeriod = Annotated[int, typer.Option(help="Wi-Fi batching period (ms); bounds the added latency.")]
HostIp = Annotated[str | None, typer.Option(help="Host IP the glasses stream to over Wi-Fi (default: primary address).")]
Attach = Annotated[bool, typer.Option(help="Receive an already running stream without controlling the glasses.")]
