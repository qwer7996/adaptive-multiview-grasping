#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
캘리브레이션에 사용된 26개 이미지 각각에서:
  - 코너 0번(배열의 첫 번째 검출 코너)의 위치를 큰 빨간 원으로 표시
  - 코너가 진행하는 방향(0번 -> 1번)을 화살표로 표시
  - 코너 배열이 가로로 먼저 진행하는지, 세로로 먼저 진행하는지 확인 가능하도록
    0, 1, 2번 코너에 순서 번호를 표시

목적: 서로 다른 극단적 각도(J6가 -79도~175도)에서 촬영한 이미지들 중,
findChessboardCorners가 코너 순서/방향을 다르게 인식한 이미지가 있는지
눈으로 한 번에 비교하기 위함입니다.

정상이라면: 모든 이미지에서 빨간 원(코너 0)이 물리적으로 "같은 모서리"
(체스보드가 안 움직였으므로) 근처에 있어야 하고, 화살표 방향도 일관되어야 합니다.
비정상이라면: 일부 이미지에서 빨간 원이 반대쪽 모서리에 있거나 화살표 방향이 뒤집혀
있을 것이고, 이것이 바로 캘리브레이션 오차의 원인입니다.

출력: calibration_data/corner_order_check/ 폴더에 각 이미지별 확인용 이미지 저장
      + 하나의 큰 그리드 이미지(all_corners_grid.png)로 한눈에 비교 가능

실행: python3 check_corner_consistency.py
"""

import os
import json
import numpy as np
import cv2

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_data")
POSES_JSON = os.path.join(DATA_DIR, "poses.json")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
OUTPUT_DIR = os.path.join(DATA_DIR, "corner_order_check")


def normalize_corner_order(corners, pattern_size):
    """compute_handeye.py와 동일한 정규화 로직 (자세한 설명은 그쪽 주석 참고)."""
    cols, rows = pattern_size
    pts = corners.reshape(rows, cols, 2)

    row_vec = pts[0, -1] - pts[0, 0]
    col_vec = pts[-1, 0] - pts[0, 0]
    row_len = np.linalg.norm(row_vec)
    col_len = np.linalg.norm(col_vec)

    if row_len < col_len:
        pts = pts.transpose(1, 0, 2)

    start = pts[0, 0]
    end = pts[-1, -1]
    if (start[0] + start[1]) > (end[0] + end[1]):
        pts = pts[::-1, ::-1]

    return pts.reshape(-1, 1, 2).astype(np.float32)


def find_chessboard(image_bgr, pattern_size):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    found, corners = cv2.findChessboardCorners(
        gray, pattern_size,
        flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not found:
        return False, None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    corners_refined = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
    return True, normalize_corner_order(corners_refined, pattern_size)


def annotate_image(image, corners, pattern_size):
    """코너 0,1,2번 강조 표시 + 진행 방향 화살표가 그려진 이미지를 반환."""
    annotated = image.copy()

    for c in corners:
        pt = tuple(c[0].astype(int))
        cv2.circle(annotated, pt, 3, (0, 200, 0), -1)

    p0 = tuple(corners[0][0].astype(int))
    p1 = tuple(corners[1][0].astype(int))
    p2 = tuple(corners[2][0].astype(int))

    cv2.circle(annotated, p0, 14, (0, 0, 255), 3)
    cv2.putText(annotated, "0", (p0[0] + 16, p0[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    cv2.circle(annotated, p1, 10, (255, 0, 0), 2)
    cv2.putText(annotated, "1", (p1[0] + 12, p1[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    cv2.circle(annotated, p2, 8, (0, 255, 255), 2)
    cv2.putText(annotated, "2", (p2[0] + 10, p2[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 200), 2)

    cv2.arrowedLine(annotated, p0, p1, (0, 0, 255), 2, tipLength=0.3)

    return annotated


def main():
    if not os.path.exists(POSES_JSON):
        print(f"[오류] {POSES_JSON} 이 없습니다. 먼저 collect_handeye_data.py를 실행하세요.")
        return

    with open(POSES_JSON, "r", encoding="utf-8") as f:
        meta = json.load(f)

    pattern_size = tuple(meta["chessboard_inner_corners"])
    captures = meta["captures"]

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    thumbnails = []
    labels = []

    print(f"[정보] {len(captures)}개 이미지의 코너 순서를 확인합니다.\n")

    for cap in captures:
        img_path = os.path.join(IMAGES_DIR, cap["image_file"])
        image = cv2.imread(img_path)
        if image is None:
            print(f"[건너뜀] 이미지를 읽을 수 없음: {img_path}")
            continue

        found, corners = find_chessboard(image, pattern_size)
        if not found:
            print(f"[건너뜀] {cap['image_file']}: 코너 검출 실패")
            continue

        annotated = annotate_image(image, corners, pattern_size)

        out_path = os.path.join(OUTPUT_DIR, f"check_{cap['image_file']}")
        cv2.imwrite(out_path, annotated)

        thumb = cv2.resize(annotated, (240, 180))
        thumbnails.append(thumb)
        labels.append(cap["image_file"])

        print(f"[완료] {cap['image_file']} -> {out_path}")

    if not thumbnails:
        print("[오류] 처리된 이미지가 없습니다.")
        return

    cols = 5
    rows = (len(thumbnails) + cols - 1) // cols
    grid_h, grid_w = rows * 200, cols * 240
    grid = np.full((grid_h, grid_w, 3), 40, dtype=np.uint8)

    for idx, (thumb, label) in enumerate(zip(thumbnails, labels)):
        r, c = idx // cols, idx % cols
        y0, x0 = r * 200, c * 240
        grid[y0:y0 + 180, x0:x0 + 240] = thumb
        cv2.putText(grid, label.replace("capture_", "").replace(".png", ""),
                    (x0 + 5, y0 + 195), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    grid_path = os.path.join(DATA_DIR, "all_corners_grid.png")
    cv2.imwrite(grid_path, grid)

    print(f"\n[완료] 전체 비교용 그리드 이미지 저장: {grid_path}")
    print("\n[확인 방법]")
    print("  1. all_corners_grid.png를 열어서 모든 이미지를 한눈에 비교하세요.")
    print("  2. 빨간 원(코너 0번)이 대부분 이미지에서 물리적으로 비슷한 위치")
    print("     (예: 항상 체스보드의 왼쪽 위 근처)에 있는지 확인하세요.")
    print("  3. 빨간 화살표(0->1 방향)가 대부분 같은 방향(예: 항상 오른쪽)을")
    print("     가리키는지 확인하세요.")
    print("  4. 소수의 이미지에서 빨간 원이 반대쪽 모서리에 있거나 화살표가")
    print("     반대 방향이면, 그 이미지들이 캘리브레이션 오차의 주범입니다.")
    print("     -> collect_handeye_data.py의 CAPTURE_POSES에서 해당 자세를 제거하고")
    print("        재수집하거나, 또는 그 이미지만 별도 처리(코너 순서 강제 반전)가 필요합니다.")


if __name__ == "__main__":
    main()
