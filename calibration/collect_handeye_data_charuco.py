#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
핸드아이 캘리브레이션(eye-in-hand)용 데이터 자동 수집 스크립트 - ChArUco 버전.

기존 collect_handeye_data.py(체스보드용)와 동작 흐름은 동일하지만,
회전 대칭 모호성 문제를 없애기 위해 체스보드 대신 ChArUco 보드를 사용합니다.

동작 순서:
  1. 로봇을 CAPTURE_POSES에 정의된 여러 자세로 하나씩 이동
  2. 각 자세에서 RealSense RGB 이미지 캡처 + ChArUco 코너 자동 검출
  3. 코너가 성공적으로 검출된 경우에만: 이미지 저장 + 그 순간의 로봇 조인트/직교좌표 저장
  4. 모든 자세를 돈 뒤, calibration_data_charuco/ 폴더에 이미지들과 poses.json이 쌓임

사전 준비:
  - create_charuco_board.py로 만든 보드를 실제 크기로 인쇄해서
    기존 체스보드가 있던 자리에 동일하게 고정 (촬영 내내 절대 움직이면 안 됨)
  - 로봇 서버(tcp_server_zeus.py, GETPOS/MOVEJ/TCP 설정 패치 적용된 버전) 실행 중
  - CAPTURE_POSES는 기존 collect_handeye_data.py와 동일한 조인트 값을 재사용해도 됩니다
    (조인트 각도는 TCP/보드 종류와 무관하게 유효합니다)

실행: python3 collect_handeye_data_charuco.py
"""

import sys
import os
import json
import time
from datetime import datetime

import numpy as np
import cv2
import pyrealsense2 as rs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zeus_client import ZeusRobotClient

# ============================================================
# 설정값
# ============================================================

# ChArUco 보드 스펙 - create_charuco_board.py와 반드시 동일하게 맞출 것
SQUARES_X = 6
SQUARES_Y = 4
SQUARE_LENGTH_MM = 45.0
MARKER_LENGTH_MM = 33.0
ARUCO_DICT = cv2.aruco.DICT_5X5_50

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_data_charuco")

SETTLE_TIME_SEC = 1.5

# 기존 collect_handeye_data.py의 CAPTURE_POSES를 그대로 재사용합니다.
# (조인트 각도이므로 보드 종류나 TCP 설정과 무관하게 유효)
CAPTURE_POSES = [
    [0.100944, 0.294013, -89.980043, -180.632348, 90.637454, 89.742884],  # top_down
    [0.100944, 24.293085, -163.980353, -90.631652, -1.320390, 1.743425],  # 45_down
    [0.100944, 16.292775, -161.980275, -90.631652, -1.318301, 1.743425],  # poses1
    [0.100944, 0.294013, -89.980043, -180.632348, 78.638614, 89.742884],  # top poses1
    [2.101021, -3.707998, -149.979811, -88.631575, -1.302290, 1.743425],  # top pose2
    [10.101795, 0.292157, -151.979889, -66.631420, -1.293704, 1.743425],  # top pose3
    [8.100789, 24.293085, -163.980353, -90.631652, -1.319694, 1.743425],  # pose_2
    [-7.898902, 24.293085, -163.980353, -90.631652, -1.318301, 1.743425],  # pose4
    [-7.898902, 24.293085, -167.980275, -90.631652, -1.316677, 1.743425],  # pose5
    [-7.884978, 24.294477, -163.466352, -90.632348, -1.382812, 1.619972],  # pose6
    [-7.884978, 24.294477, -163.466352, -104.632890, -1.382812, 1.619972],  # pose7
    [-7.884978, 24.294477, -165.466429, -104.632890, -1.382812, 15.620514],  # pose8
    [2.115408, 24.294477, -163.466352, -104.632890, -1.382812, 15.620514],  # pose9
    [4.115486, 16.294168, -163.466352, -104.632890, -1.382812, 15.620514],  # pose10
    [4.115486, 16.294168, -163.466352, -104.632890, -3.382890, 7.620204],  # pose11
    [0.115331, 26.294554, -163.466352, -104.632890, -3.382890, 7.620204],  # pose12
    [0.115331, 26.294554, -163.466352, -94.632503, -3.382890, 7.620204],  # pose14
    [22.115950, -5.705523, -149.466971, -70.632271, -19.383045, 7.620204],  # pose15
    [38.116569, -15.705678, -91.466352, -14.631730, -75.383586, 7.620204],  # pose16
    [-21.883663, -15.705678, -91.466120, 40.368657, -65.383663, 7.620204],  # pose17
    [0.100944, 24.293085, -163.980353, -90.631652, -1.320390, 11.743580],  # pose18
    [0.100944, 24.293085, -163.980353, -90.631652, -1.320390, 27.743735],  # pose19
    [0.100944, 24.293085, -167.980507, -90.631652, -1.320390, 43.743889],  # pose20
    [8.100789, 24.293085, -163.980585, -90.631652, -1.320390, 67.743425],  # pose21
    [10.100634, 24.293085, -163.980585, -90.631652, -1.320390, 95.742884],  # pose22
    [14.100557, 24.293085, -163.980585, -90.631652, -1.320390, 135.743967],  # pose23
    [14.100557, 24.293085, -163.980585, -90.631652, -1.320390, 151.743657],  # pose24
    [18.100480, 24.293085, -163.980585, -90.631652, -1.320390, 175.743193],  # pose25
    [3.100480, 24.293085, -163.980585, -90.631652, -1.320390, 35.742652],  # pose26
    [3.100480, 24.293085, -163.980585, -90.631652, -1.320390, -14.258122],  # pose27
    [3.100480, 24.293085, -163.980585, -90.631652, -1.320390, -39.258509],  # pose28
    [3.100480, 24.293085, -163.980585, -90.631652, -1.320390, -49.258663],  # pose29(구, id=29)
    [-1.899598, 24.293085, -163.980585, -90.631652, -1.320390, -59.258818],  # pose29
    [-1.899598, 24.293085, -163.980585, -90.631652, -1.320390, -79.259127],  # pose30
    [28.101330, -9.691522, -79.979192, -2.631730, -89.319848, 1.759437],  # pose31
    [28.101330, -9.689898, -79.979192, -6.631652, -89.319848, -14.239093],  # pose32
    [28.101330, 6.311881, -79.979192, -6.631652, -89.319848, -34.236618],  # pose33
    [28.101330, -29.679997, -59.979579, -6.631652, -97.319694, -34.229192],  # pose35
    [44.101021, -37.676825, -55.979657, -14.631498, -97.319694, -34.226176],  # pose36
    [44.101021, -37.675433, -55.979657, -14.631498, -97.319694, -10.225248],  # pose37
]


def load_realsense_pipeline():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    for _ in range(30):
        pipeline.wait_for_frames()
    return pipeline


def capture_color_image(pipeline):
    frames = pipeline.wait_for_frames()
    color_frame = frames.get_color_frame()
    if not color_frame:
        return None
    return np.asanyarray(color_frame.get_data())


def build_charuco_board():
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH_MM / 1000.0,
        MARKER_LENGTH_MM / 1000.0,
        dictionary,
    )
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


def detect_charuco(image_bgr, detector):
    """
    ChArUco 코너를 검출합니다.
    성공 시 (True, charuco_corners, charuco_ids), 실패 시 (False, None, None).
    최소 4개 이상의 코너가 검출되어야 유효한 것으로 간주합니다.
    """
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(image_bgr)
    if charuco_corners is None or charuco_ids is None or len(charuco_corners) < 4:
        return False, None, None
    return True, charuco_corners, charuco_ids


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    images_dir = os.path.join(OUTPUT_DIR, "images")
    os.makedirs(images_dir, exist_ok=True)

    board, detector = build_charuco_board()

    print(f"[정보] 총 {len(CAPTURE_POSES)}개 자세를 순회하며 캡처합니다.")
    print(f"[정보] ChArUco 보드: {SQUARES_X}x{SQUARES_Y} 정사각형, {SQUARE_LENGTH_MM}mm, "
          f"마커 {MARKER_LENGTH_MM}mm")
    print(f"[정보] 결과 저장 위치: {OUTPUT_DIR}\n")
    input("ChArUco 보드가 작업대에 고정되어 있고, 로봇 주변이 안전한지 확인 후 Enter를 누르세요...")

    print("[정보] 로봇 서버에 연결 중...")
    robot = ZeusRobotClient()

    print("[정보] RealSense 카메라 시작 중...")
    pipeline = load_realsense_pipeline()

    collected = []

    try:
        for idx, joints in enumerate(CAPTURE_POSES):
            print(f"\n--- [{idx+1}/{len(CAPTURE_POSES)}] 자세로 이동: {joints} ---")

            result = robot.move_joints(joints)
            if result.startswith("ERROR"):
                print(f"[건너뜀] 이동 실패: {result}")
                continue

            time.sleep(SETTLE_TIME_SEC)

            try:
                pose = robot.get_pose()
            except Exception as e:
                print(f"[건너뜀] 자세 조회 실패: {e}")
                continue

            if pose["joints"] is None or pose["cartesian"] is None:
                print("[건너뜀] 조인트 또는 직교좌표 조회값이 비어 있습니다.")
                continue

            image = capture_color_image(pipeline)
            if image is None:
                print("[건너뜀] 카메라 프레임을 가져오지 못했습니다.")
                continue

            found, charuco_corners, charuco_ids = detect_charuco(image, detector)

            preview = image.copy()
            if found:
                cv2.aruco.drawDetectedCornersCharuco(preview, charuco_corners, charuco_ids, (0, 0, 255))

            if not found:
                fail_path = os.path.join(images_dir, f"FAILED_{idx:03d}.png")
                cv2.imwrite(fail_path, preview)
                print(f"[건너뜀] ChArUco 코너 검출 실패(4개 미만). 미리보기 저장: {fail_path}")
                continue

            img_filename = f"capture_{idx:03d}.png"
            img_path = os.path.join(images_dir, img_filename)
            cv2.imwrite(img_path, image)

            preview_path = os.path.join(images_dir, f"preview_{idx:03d}.png")
            cv2.imwrite(preview_path, preview)

            collected.append({
                "index": idx,
                "image_file": img_filename,
                "joints": pose["joints"],
                "cartesian": pose["cartesian"],
                "num_charuco_corners": int(len(charuco_corners)),
                "captured_at": datetime.now().isoformat(timespec="seconds"),
            })
            print(f"[성공] ChArUco 코너 {len(charuco_corners)}개 검출. 이미지 저장: {img_filename}")

        meta_path = os.path.join(OUTPUT_DIR, "poses.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "squares_x": SQUARES_X,
                "squares_y": SQUARES_Y,
                "square_length_mm": SQUARE_LENGTH_MM,
                "marker_length_mm": MARKER_LENGTH_MM,
                "aruco_dict": int(ARUCO_DICT),
                "captures": collected,
            }, f, ensure_ascii=False, indent=2)

        print(f"\n[완료] 총 {len(CAPTURE_POSES)}개 시도 중 {len(collected)}개 성공적으로 수집됨.")
        print(f"[완료] 메타데이터 저장: {meta_path}")

        if len(collected) < 10:
            print("\n[주의] 성공적으로 수집된 자세가 10개 미만입니다.")
            print("       15~20개 이상을 권장합니다.")

    finally:
        pipeline.stop()
        robot.close()
        print("\n[정리] 카메라 및 로봇 연결을 종료했습니다.")


if __name__ == "__main__":
    main()
