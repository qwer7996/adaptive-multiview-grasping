#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
compute_handeye.py가 계산한 6가지 오일러 순열의 handeye_result_<순열>.json을
전부 읽어서, 어느 순열이 실제 로봇 가동 범위에 합리적으로 들어오는지 비교합니다.

로봇을 실제로 움직이지 않고, 목표 코너의 좌표 계산만 6번(순열마다 한 번씩) 수행합니다.

실행: python3 diagnose_convention.py
"""

import os
import sys
import glob
import json
import itertools
import numpy as np
import cv2
import pyrealsense2 as rs

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zeus_client import ZeusRobotClient

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_data")
POSES_JSON = os.path.join(DATA_DIR, "poses.json")

CAMERA_MATRIX = np.array([
    [606.62256,   0.0, 311.89185],
    [  0.0, 606.27319, 254.47063],
    [  0.0,   0.0,   1.0],
], dtype=np.float64)
DIST_COEFFS = np.zeros((5, 1), dtype=np.float64)

CHESSBOARD_INNER_CORNERS = (5, 3)
SQUARE_SIZE_MM = 45.0
TARGET_CORNER_INDEX = 0


def _Rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def _Ry(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _Rx(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


_AXIS_FUNCS = {"z": _Rz, "y": _Ry, "x": _Rx}


def make_euler_func(order):
    def func(rz_deg, ry_deg, rx_deg):
        angle_by_axis = {"z": rz_deg, "y": ry_deg, "x": rx_deg}
        R = np.eye(3)
        for axis in order:
            R = R @ _AXIS_FUNCS[axis](angle_by_axis[axis])
        return R
    return func


ALL_ORDERS = ["".join(p) for p in itertools.permutations("zyx")]
_CONVENTION_FUNCS = {order: make_euler_func(order) for order in ALL_ORDERS}


def build_object_points(pattern_size, square_size_mm):
    cols, rows = pattern_size
    objp = np.zeros((cols * rows, 3), dtype=np.float64)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    objp *= square_size_mm
    return objp


def find_chessboard(image_bgr, pattern_size):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, pattern_size,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not found:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return True, cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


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


def get_reference_range():
    if not os.path.exists(POSES_JSON):
        return None
    with open(POSES_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)
    coords = np.array([c["cartesian"][:3] for c in meta["captures"]])
    return {
        "x_range": (coords[:, 0].min(), coords[:, 0].max()),
        "y_range": (coords[:, 1].min(), coords[:, 1].max()),
        "z_range": (coords[:, 2].min(), coords[:, 2].max()),
    }


def find_available_results():
    """calibration_data 폴더에서 handeye_result_*.json 을 모두 찾습니다."""
    pattern = os.path.join(DATA_DIR, "handeye_result_*.json")
    paths = sorted(glob.glob(pattern))
    return paths


def main():
    result_paths = find_available_results()
    if not result_paths:
        print("[오류] handeye_result_*.json 파일이 하나도 없습니다.")
        print("       먼저 compute_handeye.py를 실행하세요 (6가지 순열을 한 번에 계산합니다).")
        return

    print(f"[정보] 발견된 결과 파일 {len(result_paths)}개: "
          f"{[os.path.basename(p) for p in result_paths]}\n")

    ref_range = get_reference_range()
    if ref_range:
        print("[참고] 기존 캘리브레이션 데이터의 실제 도달 좌표 범위:")
        print(f"       X: {ref_range['x_range'][0]:.1f} ~ {ref_range['x_range'][1]:.1f} mm")
        print(f"       Y: {ref_range['y_range'][0]:.1f} ~ {ref_range['y_range'][1]:.1f} mm")
        print(f"       Z: {ref_range['z_range'][0]:.1f} ~ {ref_range['z_range'][1]:.1f} mm")
        print("       (계산 결과가 이 범위에서 크게 벗어나면 해당 순열은 의심스러움)\n")

    print("[안내] 체스보드가 카메라 시야 안에 잘 보이는 자세인지 확인하세요.")
    input("준비되면 Enter를 눌러 촬영합니다...")

    image = capture_one_frame()
    found, corners = find_chessboard(image, CHESSBOARD_INNER_CORNERS)
    if not found:
        print("[오류] 체스보드 코너를 찾지 못했습니다.")
        return

    objp = build_object_points(CHESSBOARD_INNER_CORNERS, SQUARE_SIZE_MM)
    ok, rvec, tvec = cv2.solvePnP(objp, corners, CAMERA_MATRIX, DIST_COEFFS)
    if not ok:
        print("[오류] solvePnP 실패.")
        return

    R_target2cam, _ = cv2.Rodrigues(rvec)
    target_point_board = objp[TARGET_CORNER_INDEX].reshape(3, 1)
    P_cam = R_target2cam @ target_point_board + tvec
    print(f"[계산] 목표 코너의 카메라 좌표계 기준 위치 (mm): {P_cam.flatten()}\n")

    print("[정보] 로봇 서버에 연결하여 현재 자세를 조회합니다...")
    robot = ZeusRobotClient()
    try:
        pose = robot.get_pose()
        if pose["cartesian"] is None:
            print("[오류] 현재 로봇 자세를 조회하지 못했습니다.")
            return
        x, y, z, rz, ry, rx = pose["cartesian"]
        print(f"[정보] 현재 그리퍼 자세: X={x:.2f} Y={y:.2f} Z={z:.2f} "
              f"Rz={rz:.2f} Ry={ry:.2f} Rx={rx:.2f}\n")

        print("=" * 70)
        print("순열별 계산 결과 비교 (로봇 이동 없음)")
        print("=" * 70)

        P_cam_h = np.vstack([P_cam, [[1.0]]])
        plausible = []

        for result_path in result_paths:
            with open(result_path, "r", encoding="utf-8") as f:
                result = json.load(f)
            T_cam2gripper = np.array(result["T_cam2gripper_4x4"])
            order = result["euler_convention_used"]
            euler_func = _CONVENTION_FUNCS[order]

            R_gripper2base = euler_func(rz, ry, rx)
            T_gripper2base = np.eye(4)
            T_gripper2base[:3, :3] = R_gripper2base
            T_gripper2base[:3, 3] = [x, y, z]

            P_base_h = T_gripper2base @ T_cam2gripper @ P_cam_h
            P_base = P_base_h[:3, 0]

            in_range = True
            if ref_range:
                in_range = (
                    ref_range["x_range"][0] - 100 <= P_base[0] <= ref_range["x_range"][1] + 100 and
                    ref_range["y_range"][0] - 100 <= P_base[1] <= ref_range["y_range"][1] + 100 and
                    ref_range["z_range"][0] - 200 <= P_base[2] <= ref_range["z_range"][1] + 100
                )
            flag = "그럴듯함" if in_range else "범위 이탈 (의심)"
            if in_range:
                plausible.append(order)

            print(f"\n[{order}] (num_poses_used={result['num_poses_used']})")
            print(f"  계산된 좌표: X={P_base[0]:.2f}  Y={P_base[1]:.2f}  Z={P_base[2]:.2f}")
            print(f"  판정: {flag}")

        print("\n" + "=" * 70)
        if plausible:
            print(f"[결과] 그럴듯한 순열: {plausible}")
            print("       verify_handeye.py에서 이 순열의 handeye_result_*.json을 사용하도록")
            print("       RESULT_JSON 경로와 euler_to_matrix 함수를 맞춘 뒤 실제 이동 검증을 진행하세요.")
        else:
            print("[결과] 모든 순열이 범위를 이탈했습니다.")
            print("       오일러 순서 문제가 아닐 가능성이 높습니다. 다음을 의심해보세요:")
            print("         1) 체스보드 정사각형 실측 크기(45mm)가 실제와 다를 가능성 - 캘리퍼스로 재확인")
            print("         2) 캘리브레이션 데이터의 회전 다양성 부족 - 더 다양한 자세로 재수집")
            print("         3) 좌표축 정의 자체가 부호 반전(예: Y축이 반대 방향)되어 있을 가능성")

    finally:
        robot.close()


if __name__ == "__main__":
    main()
