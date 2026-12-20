#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RealSense D435i 컬러 스트림의 intrinsics(fx, fy, ppx, ppy 등)를 조회합니다."""

import pyrealsense2 as rs

pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipeline.start(config)

intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
print(intr)
print()
print(f"fx = {intr.fx}")
print(f"fy = {intr.fy}")
print(f"ppx (cx) = {intr.ppx}")
print(f"ppy (cy) = {intr.ppy}")
print(f"왜곡 모델: {intr.model}")
print(f"왜곡 계수: {intr.coeffs}")

pipeline.stop()
