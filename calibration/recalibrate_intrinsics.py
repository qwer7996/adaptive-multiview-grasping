#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
이미 수집한 ChArUco 이미지들(calibration_data_charuco/images/)을 재사용해서
카메라의 실제 intrinsics(fx, fy, cx, cy, 왜곡계수)를 직접 재계산합니다.

배경:
  지금까지는 RealSense 공장 출고 intrinsics(get_intrinsics.py로 조회한 값)를
  그대로 믿고 핸드아이 캘리브레이션(외부 파라미터)만 계산해왔습니다.
  하지만 표준적인 캘리브레이션 워크플로우는 "정확한 내부 파라미터 위에서
  외부 파라미터를 계산"하는 순서를 요구합니다 (MATLAB 공식 문서 등에서 강조).
  이미 촬영해둔 ChArUco 이미지로 intrinsics를 직접 재계산해서, 공장값과
  실측값이 얼마나 차이나는지 확인하고 필요하면 교체합니다.

동작 순서:
  1. calibration_data_charuco/poses.json에서 캡처 목록을 읽음
  2. 각 이미지에서 ChArUco 코너(ID 포함)를 재검출
  3. board.matchImagePoints()로 3D-2D 대응점을 뽑아 전체 이미지에 대해 축적
  4. cv2.calibrateCamera()로 카메라 행렬 + 왜곡계수를 한 번에 최적화
  5. 재투영 오차(RMS)를 출력해서 보정 품질을 확인
  6. 결과를 camera_intrinsics_recalibrated.json으로 저장

실행: python3 recalibrate_intrinsics.py
"""

import os
import json
import numpy as np
import cv2

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_data_charuco")
POSES_JSON = os.path.join(DATA_DIR, "poses.json")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
OUTPUT_JSON = os.path.join(DATA_DIR, "camera_intrinsics_recalibrated.json")

# 기존(RealSense 공장 출고값) - 비교용으로 함께 출력
FACTORY_CAMERA_MATRIX = np.array([
    [606.62256,   0.0, 311.89185],
    [  0.0, 606.27319, 254.47063],
    [  0.0,   0.0,   1.0],
], dtype=np.float64)
FACTORY_DIST_COEFFS = np.zeros(5, dtype=np.float64)

IMAGE_SIZE = (640, 480)  # 캡처 해상도 (get_intrinsics.py, collect_handeye_data_charuco.py와 동일)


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


def main():
    if not os.path.exists(POSES_JSON):
        print(f"[오류] {POSES_JSON} 이 없습니다.")
        return

    with open(POSES_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    board, detector = build_charuco_board(
        meta["squares_x"], meta["squares_y"],
        meta["square_length_mm"], meta["marker_length_mm"],
        meta["aruco_dict"]
    )
    captures = meta["captures"]

    print(f"[정보] {len(captures)}개 이미지로 intrinsics 재보정을 시작합니다.\n")

    all_obj_points = []
    all_img_points = []
    used_files = []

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

        obj_points, img_points = board.matchImagePoints(charuco_corners, charuco_ids)
        if obj_points is None or len(obj_points) < 4:
            print(f"[건너뜀] {cap['image_file']}: matchImagePoints 결과 부족")
            continue

        all_obj_points.append(obj_points)
        all_img_points.append(img_points)
        used_files.append(cap["image_file"])

    used = len(all_obj_points)
    print(f"\n[정보] intrinsics 계산에 사용된 유효 이미지: {used}개\n")
    if used < 10:
        print("[경고] intrinsics 재보정에는 보통 15장 이상을 권장합니다.")
        print("       10장 미만이면 결과가 불안정할 수 있습니다.")
    if used < 3:
        print("[오류] 최소 3장 이상 필요합니다.")
        return

    # 카메라 캘리브레이션 실행 (초기값 없이 처음부터 최적화)
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        all_obj_points, all_img_points, IMAGE_SIZE, None, None
    )

    print("=" * 60)
    print("[결과] 재계산된 intrinsics")
    print("=" * 60)
    print(f"재투영 오차(RMS): {ret:.4f} px  (1px 미만이면 양호, 2px 넘으면 데이터 재검토 필요)")
    print(f"\ncamera_matrix (fx, fy, cx, cy):")
    print(f"  fx = {camera_matrix[0,0]:.4f}")
    print(f"  fy = {camera_matrix[1,1]:.4f}")
    print(f"  cx = {camera_matrix[0,2]:.4f}")
    print(f"  cy = {camera_matrix[1,2]:.4f}")
    print(f"\ndist_coeffs: {dist_coeffs.flatten()}")

    print("\n" + "=" * 60)
    print("[비교] 기존 RealSense 공장 출고값과의 차이")
    print("=" * 60)
    print(f"fx: 공장값={FACTORY_CAMERA_MATRIX[0,0]:.2f}  재계산값={camera_matrix[0,0]:.2f}  "
          f"차이={abs(FACTORY_CAMERA_MATRIX[0,0]-camera_matrix[0,0]):.2f}")
    print(f"fy: 공장값={FACTORY_CAMERA_MATRIX[1,1]:.2f}  재계산값={camera_matrix[1,1]:.2f}  "
          f"차이={abs(FACTORY_CAMERA_MATRIX[1,1]-camera_matrix[1,1]):.2f}")
    print(f"cx: 공장값={FACTORY_CAMERA_MATRIX[0,2]:.2f}  재계산값={camera_matrix[0,2]:.2f}  "
          f"차이={abs(FACTORY_CAMERA_MATRIX[0,2]-camera_matrix[0,2]):.2f}")
    print(f"cy: 공장값={FACTORY_CAMERA_MATRIX[1,2]:.2f}  재계산값={camera_matrix[1,2]:.2f}  "
          f"차이={abs(FACTORY_CAMERA_MATRIX[1,2]-camera_matrix[1,2]):.2f}")

    # 각 이미지별 재투영 오차도 확인 (특정 이미지가 유독 나쁘면 데이터 품질 문제)
    per_image_errors = []
    for i in range(len(all_obj_points)):
        projected, _ = cv2.projectPoints(all_obj_points[i], rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
        error = cv2.norm(all_img_points[i], projected, cv2.NORM_L2) / len(projected)
        per_image_errors.append((used_files[i], error))

    per_image_errors.sort(key=lambda x: x[1], reverse=True)
    print("\n[자세별 재투영 오차] (px, 큰 순서)")
    for fname, err in per_image_errors[:10]:
        print(f"  {fname}: {err:.3f}px")

    result = {
        "reprojection_error_rms_px": float(ret),
        "camera_matrix": camera_matrix.tolist(),
        "dist_coeffs": dist_coeffs.flatten().tolist(),
        "image_size": IMAGE_SIZE,
        "num_images_used": used,
        "factory_camera_matrix": FACTORY_CAMERA_MATRIX.tolist(),
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n[완료] 결과 저장: {OUTPUT_JSON}")
    print("\n[다음 단계] 재투영 오차(RMS)가 1px 이하로 양호하다면, 이 재계산된")
    print("           camera_matrix/dist_coeffs를 compute_handeye_charuco.py와")
    print("           verify_handeye_charuco.py의 CAMERA_MATRIX/DIST_COEFFS에 반영하고")
    print("           핸드아이 캘리브레이션을 다시 계산하세요.")


if __name__ == "__main__":
    main()
