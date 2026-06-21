"""Perception module proxy.

The perception vertical (⓶, Matthieu) runs YOLO + face detector on the Jetson
and publishes 'detections' messages by connecting TO this orchestrator's WS bus
as a client.

This module's job:
  1. When perception is live — nothing to do; ws_server.py already relays
     frames and beats system_state("perception").
  2. When perception is offline — emit an empty detections frame so the
     dashboard panel renders a live (empty) feed instead of going stale.

See outcast_virus/HOOK_PERCEPTION.md for exactly what Matthieu needs to implement.
"""
from __future__ import annotations
import asyncio
import logging
import math
import time

from .base import AbstractModule
from ..bus import router
from .. import config
from ..state import fallback

log = logging.getLogger(__name__)


class PerceptionModule(AbstractModule):
    name = "perception"

    async def run(self) -> None:
        log.info(
            "[perception] proxy active — Jetson publishes detections to "
            "ws://ORCHESTRATOR_IP:%d",
            config.BUS_PORT,
        )
        dt = 1.0 / config.MOCK_POSE_HZ  # same low rate as nav mock
        while True:
            await asyncio.sleep(dt)
            if config.EMIT_MOCK_DETECTIONS and not fallback.perception_is_live():
                t = time.monotonic()
                wobble = 0.02 * math.sin(t * 0.7)
                await router.publish("detections", {
                    "t": round(t, 3),
                    "source": "demo",
                    "objects": [
                        {
                            "id": 1,
                            "cls": "person",
                            "conf": 0.91,
                            "bbox": [0.38 + wobble, 0.28, 0.14, 0.32],
                            "is_primary": True,
                            "confirmed": False,
                            "allegiance": "foe",
                        },
                        {
                            "id": 2,
                            "cls": "vehicle",
                            "conf": 0.76,
                            "bbox": [0.68, 0.52, 0.2, 0.16],
                            "is_candidate": True,
                            "allegiance": "foe",
                        },
                    ],
                })
