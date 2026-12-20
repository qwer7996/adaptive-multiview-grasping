#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_handeye_charuco.py로 구한 T_cam2gripper 행렬의 정확도를 실제 로봇으로 검증합니다.
(체스보드 버전 verify_handeye.py와 동일한 절차, ChArUco 검출만 다름)

원리:
  1. 카메라로 ChArUco 보드를 촬영하고 코너들(ID 포함)을 검출
  2. 검출된 코너 중 하나(기본값: 가장 작은 ID)를 검증 대상으로 선택
     - ID가 고유하므로 어느 촬영에서든 항상 같은 물리적 위치를 가리킴
       (체스보드 버전과 달리 회전 모호성 문제 없음)
  3. solvePnP로 그 코너의 카메라 좌표계 기준 3D 위치(P_cam) 계산
  4. 현재 로봇 자세(GETPOS)로 그리퍼->베이스 변환(T_gripper2base) 계산
  5. P_base = T_gripper2base @ T_cam2gripper @ P_cam 로 로봇 베이스 기준 좌표 계산
  6. 안전을 위해 Z를 SAFE_Z_OFFSET_MM만큼 위로 띄운 위치로 로봇을 이동
  7. 실제로 그리퍼가 표시된 코너 위에 오는지 눈으로/자로 확인, 오차를 mm 단위로 실측

주의:
  - 이 스크립트는 계산된 좌표로 로봇을 실제로 이동시킵니다.
  - 반드시 로봇 주변 안전을 확인하고, 처음에는 Z를 충분히 띄운 상태로 테스트하세요.

실행: python3 verify_handeye_charuco.py
"""

import os
import sys
import json
import numpy as np
import cv2
import pyrealsense2 as rs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zeus_client import ZeusRobotClient

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_data_charuco")
POSES_JSON = os.path.join(DATA_DIR, "poses.json")

# compute_handeye_charuco.py에서 '그럴듯함'으로 확인된 순열의 결과 파일로 맞추세요.
RESULT_JSON = os.path.join(DATA_DIR, "handeye_result_zyx.json")
VERIFY_IMAGE_PATH = os.path.join(DATA_DIR, "verify_capture.png")
VERIFY_MARKED_PATH = os.path.join(DATA_DIR, "verify_marked.png")

# recalibrate_intrinsics.py로 재계산한 값 (compute_handeye_charuco.py와 반드시 동일하게 유지)
CAMERA_MATRIX = np.array([
    [606.8301,   0.0, 319.1890],
    [  0.0, 605.8021, 238.1561],
    [  0.0,   0.0,   1.0],
], dtype=np.float64)
DIST_COEFFS = np.array([0.02770456, 0.8330486, -0.011394, 0.00401464, -3.17539922], dtype=np.float64).reshape(5, 1)

# 검증에 사용할 ChArUco 코너 ID (0 ~ 14). ID는 항상 같은 물리적 위치를 가리킵니다.
TARGET_CORNER_ID = 0

SAFE_Z_OFFSET_MM = 150.0


def euler_to_matrix(order, rz_deg, ry_deg, rx_deg):
    """compute_handeye_charuco.py와 동일한 오일러 순열 함수. order는 RESULT_JSON의 값과 맞춰야 함."""
    rz, ry, rx = np.radians([rz_deg, ry_deg, rx_deg])
    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    angle_by_axis = {"z": Rz, "y": Ry, "x": Rx}
    R = np.eye(3)
    for axis in order:
        R = R @ angle_by_axis[axis]
    return R


def build_charuco_board(squares_x, squares_y, square_length_mm, marker_length_mm, aruco_dict_id):
    dictionary = cv2.aruco.getPredefinedDictionary(aruco_dict_id)
    board = cv2.aruco.CharucoBoard(
        (squares_x, squares_y),
        square_length_mm / 1000.0,
        marker_length_mm / 1000.0,
        dictionary,
    )
    detector = cv2.aruco.CharucoDetector(board)
    return board, detector


def detect_charuco(image_bgr, detector):
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(image_bgr)
    if charuco_corners is None or charuco_ids is None or len(charuco_corners) < 4:
        return False, None, None
    return True, charuco_corners, charuco_ids


def solve_pnp_charuco(board, charuco_corners, charuco_ids, camera_matrix, dist_coeffs):
    all_3d_points_mm = board.getChessboardCorners() * 1000.0
    ids_flat = charuco_ids.flatten()
    objp = all_3d_points_mm[ids_flat]
    ok, rvec, tvec = cv2.solvePnP(objp, charuco_corners, camera_matrix, dist_coeffs)
    return ok, rvec, tvec, objp


def capture_one_frame():
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    try:
        for _ in range(30):
            pipeline.wait_for_frames()
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        return np.asanyarray(color_frame.get_data())
    finally:
        pipeline.stop()


def main():
    if not os.path.exists(RESULT_JSON):
        print(f"[오류] {RESULT_JSON} 이 없습니다. 먼저 compute_handeye_charuco.py를 실행하세요.")
        return
    if not os.path.exists(POSES_JSON):
        print(f"[오류] {POSES_JSON} 이 없습니다. 보드 스펙을 알 수 없습니다.")
        return

    with open(RESULT_JSON, "r", encoding="utf-8") as f:
        result = json.load(f)
    T_cam2gripper = np.array(result["T_cam2gripper_4x4"])
    euler_order = result["euler_convention_used"]
    print(f"[정보] 저장된 T_cam2gripper 행렬을 불러왔습니다. (오일러 순열: {euler_order})")

    with open(POSES_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)
    board, detector = build_charuco_board(
        meta["squares_x"], meta["squares_y"],
        meta["square_length_mm"], meta["marker_length_mm"],
        meta["aruco_dict"]
    )

    print("\n[안내] ChArUco 보드가 카메라 시야 안에 잘 보이는 자세인지 확인하세요.")
    print("       (캘리브레이션 때 썼던 자세 중 하나를 그대로 써도 됩니다.)")
    input("준비되면 Enter를 눌러 촬영합니다...")

    print("[정보] 카메라 촬영 중...")
    image = capture_one_frame()
    cv2.imwrite(VERIFY_IMAGE_PATH, image)

    found, charuco_corners, charuco_ids = detect_charuco(image, detector)
    if not found:
        print("[오류] ChArUco 코너를 찾지 못했습니다. 각도/조명을 확인하고 다시 시도하세요.")
        return

    ids_flat = charuco_ids.flatten()
    if TARGET_CORNER_ID not in ids_flat:
        print(f"[오류] 목표 코너 ID={TARGET_CORNER_ID}가 이번 촬영에서 검출되지 않았습니다.")
        print(f"       검출된 ID 목록: {sorted(ids_flat.tolist())}")
        print("       TARGET_CORNER_ID를 검출된 ID 중 하나로 바꾸거나, 보드가 더 잘 보이는 자세로 재시도하세요.")
        return

    ok, rvec, tvec, objp = solve_pnp_charuco(board, charuco_corners, charuco_ids, CAMERA_MATRIX, DIST_COEFFS)
    if not ok:
        print("[오류] solvePnP 실패.")
        return

    target_local_idx = int(np.where(ids_flat == TARGET_CORNER_ID)[0][0])

    marked = image.copy()
    cv2.aruco.drawDetectedCornersCharuco(marked, charuco_corners, charuco_ids, (0, 255, 0))
    target_px = tuple(charuco_corners[target_local_idx][0].astype(int))
    cv2.circle(marked, target_px, 12, (0, 0, 255), 3)
    cv2.putText(marked, f"TARGET id={TARGET_CORNER_ID}", (target_px[0] + 15, target_px[1]),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imwrite(VERIFY_MARKED_PATH, marked)
    print(f"[정보] 검증 대상 코너를 표시한 이미지 저장: {VERIFY_MARKED_PATH}")

    target_point_board = objp[target_local_idx].reshape(3, 1)

    R_target2cam, _ = cv2.Rodrigues(rvec)
    P_cam = R_target2cam @ target_point_board + tvec

    print(f"\n[계산] 목표 코너의 카메라 좌표계 기준 위치 (mm): {P_cam.flatten()}")

    print("[정보] 로봇 서버에 연결하여 현재 자세를 조회합니다...")
    robot = ZeusRobotClient()
    try:
        pose = robot.get_pose()
        if pose["cartesian"] is None:
            print("[오류] 현재 로봇 자세를 조회하지 못했습니다.")
            return
        x, y, z, rz, ry, rx = pose["cartesian"]
        R_gripper2base = euler_to_matrix(euler_order, rz, ry, rx)
        t_gripper2base = np.array([[x], [y], [z]])

        T_gripper2base = np.eye(4)
        T_gripper2base[:3, :3] = R_gripper2base
        T_gripper2base[:3, 3] = t_gripper2base.flatten()

        P_cam_h = np.vstack([P_cam, [[1.0]]])
        P_base_h = T_gripper2base @ T_cam2gripper @ P_cam_h
        P_base = P_base_h[:3, 0]

        print(f"\n[계산] 목표 코너의 로봇 베이스 좌표계 기준 위치 (mm): {P_base}")

        # 안전장치: 기존 캘리브레이션 데이터의 실제 도달 범위와 비교해서
        # 크게 벗어나면 이동 전에 강하게 경고합니다.
        with open(POSES_JSON, "r", encoding="utf-8") as pf:
            ref_meta = json.load(pf)
        ref_coords = np.array([c["cartesian"][:3] for c in ref_meta["captures"]])
        ref_min = ref_coords.min(axis=0) - 100  # 여유 100mm
        ref_max = ref_coords.max(axis=0) + 100
        out_of_range = not (
            ref_min[0] <= P_base[0] <= ref_max[0] and
            ref_min[1] <= P_base[1] <= ref_max[1] and
            ref_min[2] <= P_base[2] <= ref_max[2]
        )
        if out_of_range:
            print("\n[경고] 계산된 좌표가 기존 캘리브레이션 데이터의 실제 도달 범위")
            print(f"       (X:{ref_coords[:,0].min():.0f}~{ref_coords[:,0].max():.0f}, "
                  f"Y:{ref_coords[:,1].min():.0f}~{ref_coords[:,1].max():.0f}, "
                  f"Z:{ref_coords[:,2].min():.0f}~{ref_coords[:,2].max():.0f})를")
            print("       크게 벗어났습니다. 계산 자체가 잘못됐을 가능성이 높습니다.")
            print("       verify_marked.png를 열어서 TARGET_CORNER_ID가 올바른 물리적")
            print("       위치를 가리키는지 반드시 먼저 확인하세요.")
            confirm2 = input("       그래도 계속 진행하시겠습니까? 매우 위험할 수 있습니다 (y/N): ").strip().lower()
            if confirm2 != 'y':
                print("[취소] 안전을 위해 이동을 취소했습니다.")
                return

        safe_x, safe_y, safe_z = P_base[0], P_base[1], P_base[2] + SAFE_Z_OFFSET_MM

        print(f"\n[다음 동작] 안전 높이로 먼저 이동: X={safe_x:.2f}, Y={safe_y:.2f}, "
              f"Z={safe_z:.2f} (목표보다 {SAFE_Z_OFFSET_MM}mm 위)")
        print(f"            현재 방향(Rz,Ry,Rx)은 유지: {rz:.2f}, {ry:.2f}, {rx:.2f}")
        confirm = input("로봇 주변 안전을 확인했다면 y를 입력하세요 (다른 키는 취소): ").strip().lower()
        if confirm != 'y':
            print("[취소] 이동하지 않았습니다.")
            return

        result_move = robot.move(safe_x, safe_y, safe_z, rz, ry, rx)
        if result_move.startswith("ERROR"):
            print(f"[실패] 이동 중 오류: {result_move}")
            return

        print("\n[완료] 안전 높이로 이동했습니다.")
        print(f"[확인 방법] 그리퍼 바로 아래 {SAFE_Z_OFFSET_MM}mm 지점이 {VERIFY_MARKED_PATH}에")
        print("           빨간 원으로 표시된 코너와 실제로 일치하는지 자로 재서 오차(mm)를 기록하세요.")

    finally:
        robot.close()


if __name__ == "__main__":
    main()
