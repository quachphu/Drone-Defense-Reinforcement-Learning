"""Desktop demo telemetry when Jetson / ROS feeds are offline.

Publishes SLAM status, odometry, path, and point cloud so the Drone tab
dashboard renders live panels without hardware attached.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time

from .base import AbstractModule
from .. import config
from ..bus import router
from ..state import fallback

log = logging.getLogger(__name__)

_CIRCLE_R = 2.0
_CIRCLE_SPEED = 0.12
_PATH: list[dict] = []


def _mock_odometry(t: float) -> dict:
    angle = t * _CIRCLE_SPEED
    x = _CIRCLE_R * math.cos(angle)
    y = _CIRCLE_R * math.sin(angle)
    z = 1.5
    qz = math.sin(angle / 2)
    qw = math.cos(angle / 2)
    speed = _CIRCLE_R * _CIRCLE_SPEED
    return {
        "t": round(t, 3),
        "x": round(x, 3),
        "y": round(y, 3),
        "z": z,
        "qx": 0.0,
        "qy": 0.0,
        "qz": round(qz, 4),
        "qw": round(qw, 4),
        "vx": round(-speed * math.sin(angle), 3),
        "vy": round(speed * math.cos(angle), 3),
        "vz": 0.0,
        "wx": 0.0,
        "wy": 0.0,
        "wz": round(_CIRCLE_SPEED, 3),
        "tracking": "TRACKING",
    }


def _mock_point_cloud(t: float) -> dict:
    points = []
    for i in range(180):
        a = (i / 180) * math.tau + t * 0.05
        r = 1.2 + 0.4 * math.sin(i * 0.17)
        points.append({
            "x": round(r * math.cos(a), 3),
            "y": round(r * math.sin(a), 3),
            "z": round(0.15 * math.sin(i * 0.31 + t), 3),
        })
    return {"t": round(t, 3), "frame_id": "map", "points": points, "total_points": len(points)}


class DemoModule(AbstractModule):
    name = "demo"

    async def run(self) -> None:
        if not config.EMIT_MOCK_SLAM:
            log.info("[demo] mock SLAM disabled")
            while True:
                await asyncio.sleep(3600)

        log.info("[demo] mock SLAM active — Jetson/ROS offline")
        global _PATH
        dt = 1.0 / max(0.5, config.MOCK_POSE_HZ)
        seq = 0
        while True:
            await asyncio.sleep(dt)
            if fallback.nav_is_live():
                continue

            now = time.monotonic()
            seq += 1
            odom = _mock_odometry(now)

            _PATH.append({"t": odom["t"], "x": odom["x"], "y": odom["y"], "z": odom["z"]})
            if len(_PATH) > config.ROS_SLAM_PATH_MAX_POSES:
                _PATH = _PATH[-config.ROS_SLAM_PATH_MAX_POSES:]

            await router.publish("slam_status", {
                "t": odom["t"],
                "tracking": "TRACKING",
                "connected": True,
                "camera_frames": seq,
                "annotated_frames": seq,
                "dropped_frames": 0,
            })
            await router.publish("slam_odometry", odom)
            await router.publish("slam_path", {"t": odom["t"], "frame_id": "map", "poses": _PATH[-80:]})
            await router.publish("slam_point_cloud", _mock_point_cloud(now))
