#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
collect_handeye_data_charuco.py로 모은 데이터를 읽어
cv2.calibrateHandEye()로 카메라->그리퍼 변환 행렬을 계산합니다.

체스보드 버전(compute_handeye.py)과의 핵심 차이:
  ChArUco 보드는 각 코너에 고유 ID가 부여되어 있어, 회전/대칭 모호성이
  구조적으로 없습니다. 따라서 이전 버전에서 필요했던 코너 순서 정규화나
  180도 뒤집힘 판별(solve_pnp_disambiguated) 로직이 전혀 필요 없습니다.
  검출된 charuco_ids에 대응하는 3D 좌표만 골라 바로 solvePnP를 풀면 됩니다.

동작 순서:
  1. poses.json에서 각 캡처의 직교좌표(X,Y,Z,Rz,Ry,Rx)를 읽음
  2. 각 이미지에서 ChArUco 코너를 재검출 (ID 포함)
  3. 검출된 ID에 대응하는 3D 좌표만 골라 solvePnP로 체스보드->카메라 변환 계산
  4. 6가지 오일러 순열 각각에 대해 그리퍼->베이스 변환을 다르게 구성하고
     cv2.calibrateHandEye()를 6번 호출
  5. 각 결과를 handeye_result_<순열>.json으로 저장 + 일관성 오차 계산

실행: python3 compute_handeye_charuco.py
"""

import os
import json
import itertools
import numpy as np
import cv2

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_data_charuco")
POSES_JSON = os.path.join(DATA_DIR, "poses.json")
IMAGES_DIR = os.path.join(DATA_DIR, "images")

# recalibrate_intrinsics.py로 39개 ChArUco 이미지에서 직접 재계산한 값
# (재투영 오차 RMS 0.32px로 양호. 기존 RealSense 공장값 대비 cx/cy가 각각
#  7.3px/16.3px 차이가 있었음 - 이게 실측 검증 오차의 주요 원인으로 추정됨)
CAMERA_MATRIX = np.array([
    [606.8301,   0.0, 319.1890],
    [  0.0, 605.8021, 238.1561],
    [  0.0,   0.0,   1.0],
], dtype=np.float64)
DIST_COEFFS = np.array([0.02770456, 0.8330486, -0.011394, 0.00401464, -3.17539922], dtype=np.float64).reshape(5, 1)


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
    """
    검출된 charuco_ids에 대응하는 3D 좌표만 골라서 solvePnP를 풉니다.
    ID 기반이라 코너 순서/회전 모호성 문제가 없습니다.
    """
    all_3d_points = board.getChessboardCorners()  # (N, 3), mm 단위가 아니라 board 생성 시 단위(m)
    all_3d_points_mm = all_3d_points * 1000.0     # m -> mm로 통일 (poses.json의 cartesian이 mm이므로)

    ids_flat = charuco_ids.flatten()
    objp = all_3d_points_mm[ids_flat]  # 검출된 순서에 맞춰 3D 좌표 선택

    ok, rvec, tvec = cv2.solvePnP(objp, charuco_corners, camera_matrix, dist_coeffs)
    return ok, rvec, tvec


def compute_consistency_error(R_cam2gripper, t_cam2gripper, R_gripper2base_list,
                                t_gripper2base_list, R_target2cam_list, t_target2cam_list):
    """
    T_cam2gripper가 정확하다면, 보드는 고정되어 있으므로 모든 자세에서 계산한
    '보드의 베이스 좌표계 위치'가 서로 거의 일치해야 합니다.
    """
    T_cam2gripper = np.eye(4)
    T_cam2gripper[:3, :3] = R_cam2gripper
    T_cam2gripper[:3, 3] = t_cam2gripper.flatten()

    board_positions_in_base = []
    n = len(R_gripper2base_list)
    for i in range(n):
        T_gripper2base = np.eye(4)
        T_gripper2base[:3, :3] = R_gripper2base_list[i]
        T_gripper2base[:3, 3] = t_gripper2base_list[i].flatten()

        T_target2cam = np.eye(4)
        T_target2cam[:3, :3] = R_target2cam_list[i]
        T_target2cam[:3, 3] = t_target2cam_list[i].flatten()

        T_target2base = T_gripper2base @ T_cam2gripper @ T_target2cam
        board_positions_in_base.append(T_target2base[:3, 3])

    board_positions_in_base = np.array(board_positions_in_base)
    mean_pos = board_positions_in_base.mean(axis=0)
    distances = np.linalg.norm(board_positions_in_base - mean_pos, axis=1)

    return {
        "mean_position_mm": mean_pos.tolist(),
        "std_mm": float(distances.std()),
        "max_deviation_mm": float(distances.max()),
        "mean_deviation_mm": float(distances.mean()),
        "per_pose_deviation_mm": distances.tolist(),
    }


def main():
    if not os.path.exists(POSES_JSON):
        print(f"[오류] {POSES_JSON} 파일이 없습니다. 먼저 collect_handeye_data_charuco.py를 실행하세요.")
        return

    with open(POSES_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    board, detector = build_charuco_board(
        meta["squares_x"], meta["squares_y"],
        meta["square_length_mm"], meta["marker_length_mm"],
        meta["aruco_dict"]
    )
    captures = meta["captures"]

    print(f"[정보] {len(captures)}개 캡처 데이터를 로드했습니다.")
    print(f"[정보] ChArUco 보드: {meta['squares_x']}x{meta['squares_y']}, "
          f"{meta['square_length_mm']}mm, 마커 {meta['marker_length_mm']}mm")
    print(f"[정보] 테스트할 오일러 순열: {ALL_ORDERS}\n")

    R_target2cam_list = []
    t_target2cam_list = []
    cartesian_list = []
    image_files = []

    for cap in captures:
        img_path = os.path.join(IMAGES_DIR, cap["image_file"])
        image = cv2.imread(img_path)
        if image is None:
            print(f"[건너뜀] 이미지를 읽을 수 없음: {img_path}")
            continue

        found, charuco_corners, charuco_ids = detect_charuco(image, detector)
        if not found:
            print(f"[건너뜀] {cap['image_file']}: ChArUco 코너 재검출 실패")
            continue

        ok, rvec, tvec = solve_pnp_charuco(board, charuco_corners, charuco_ids, CAMERA_MATRIX, DIST_COEFFS)
        if not ok:
            print(f"[건너뜀] {cap['image_file']}: solvePnP 실패")
            continue
        R_target2cam, _ = cv2.Rodrigues(rvec)

        R_target2cam_list.append(R_target2cam)
        t_target2cam_list.append(tvec)
        cartesian_list.append(cap["cartesian"])
        image_files.append(cap["image_file"])

    used = len(cartesian_list)
    print(f"\n[정보] 계산에 실제 사용된 유효 데이터: {used}개\n")
    if used < 3:
        print("[오류] calibrateHandEye에는 최소 3개 이상의 서로 다른 자세가 필요합니다.")
        return

    results_summary = []
    error_stats_by_order = {}

    for order in ALL_ORDERS:
        euler_func = _CONVENTION_FUNCS[order]

        R_gripper2base_list = []
        t_gripper2base_list = []
        for (x, y, z, rz, ry, rx) in cartesian_list:
            R_gripper2base_list.append(euler_func(rz, ry, rx))
            t_gripper2base_list.append(np.array([[x], [y], [z]], dtype=np.float64))

        try:
            R_cam2gripper, t_cam2gripper = cv2.calibrateHandEye(
                R_gripper2base_list, t_gripper2base_list,
                R_target2cam_list, t_target2cam_list,
                method=cv2.CALIB_HAND_EYE_TSAI
            )
        except cv2.error as e:
            print(f"[{order}] 계산 실패: {e}")
            continue

        T_cam2gripper = np.eye(4)
        T_cam2gripper[:3, :3] = R_cam2gripper
        T_cam2gripper[:3, 3] = t_cam2gripper.flatten()

        error_stats = compute_consistency_error(
            R_cam2gripper, t_cam2gripper,
            R_gripper2base_list, t_gripper2base_list,
            R_target2cam_list, t_target2cam_list
        )

        result = {
            "R_cam2gripper": R_cam2gripper.tolist(),
            "t_cam2gripper_mm": t_cam2gripper.flatten().tolist(),
            "T_cam2gripper_4x4": T_cam2gripper.tolist(),
            "num_poses_used": used,
            "method": "CALIB_HAND_EYE_TSAI",
            "euler_convention_used": order,
            "camera_matrix_used": CAMERA_MATRIX.tolist(),
            "consistency_error": error_stats,
        }

        result_path = os.path.join(DATA_DIR, f"handeye_result_{order}.json")
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"[{order}] 계산 완료 -> {result_path}")
        print(f"         t_cam2gripper = {t_cam2gripper.flatten()}")
        print(f"         일관성 오차: 표준편차={error_stats['std_mm']:.2f}mm, "
              f"최대={error_stats['max_deviation_mm']:.2f}mm, "
              f"평균={error_stats['mean_deviation_mm']:.2f}mm")
        print(f"         보드의 로봇 베이스 기준 평균 위치: {np.array(error_stats['mean_position_mm'])}")
        print(f"         (참고: 로봇 실제 도달 범위는 X:-219~98, Y:204~444, Z:134~416 였음)")

        results_summary.append((order, error_stats['std_mm'], error_stats['max_deviation_mm']))
        error_stats_by_order[order] = error_stats

    print("\n" + "=" * 60)
    print("[요약] 오일러 순열별 일관성 오차 (작을수록 좋음)")
    print("=" * 60)
    results_summary.sort(key=lambda r: r[1])
    for order, std, max_dev in results_summary:
        print(f"  {order}: 표준편차={std:8.2f}mm  최대편차={max_dev:8.2f}mm")

    if results_summary:
        best_order = results_summary[0][0]
        best_std = results_summary[0][1]
        print(f"\n[결론] 가장 일관성 높은 순열: '{best_order}' (표준편차 {best_std:.2f}mm)")
        if best_std > 20:
            print("[경고] 여전히 표준편차가 20mm를 넘습니다.")
            print("       ChArUco로도 해결이 안 된다면 카메라 마운트 고정/intrinsics를 재검토하세요.")
        elif best_std > 5:
            print("[주의] 표준편차가 5~20mm 수준입니다. 사용은 가능하나 정밀 작업에는 부족할 수 있습니다.")
        else:
            print("[양호] 표준편차가 5mm 미만으로 안정적입니다.")

        per_pose = error_stats_by_order[best_order]["per_pose_deviation_mm"]
        pose_errors = list(zip(image_files, per_pose))
        pose_errors.sort(key=lambda p: p[1], reverse=True)

        print(f"\n[자세별 상세] '{best_order}' 기준, 오차 큰 순서 (mm)")
        for fname, dev in pose_errors:
            marker = "  <- 이상치 의심" if dev > 2 * best_std else ""
            print(f"  {fname}: {dev:8.2f}mm{marker}")

    print("\n다음: 가장 일관성 높은 순열로 verify_handeye.py를 맞춰 실측 검증을 진행하세요.")


if __name__ == "__main__":
    main()
