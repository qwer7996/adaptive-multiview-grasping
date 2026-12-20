#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ChArUco 보드를 생성합니다. 기존에 쓰던 체스보드(내부 코너 5x3, 45mm)와
같은 물리적 크기/배치를 유지하되, 각 검은 칸에 고유한 ArUco 마커를 넣어
회전/대칭 모호성 문제를 구조적으로 없앱니다.

배경 (왜 체스보드에서 교체하는가):
  기존 5x3 체스보드는 가로/세로 모두 홀수 코너 개수라 회전 대칭성이 있어,
  카메라 각도에 따라 findChessboardCorners가 코너 순서/방향을
  다르게 인식하는 문제가 있었습니다 (OpenCV 공식 문서에서도 이 문제를
  명시: 가로/세로 코너 수가 둘 다 짝수거나 둘 다 홀수면 180도 모호성 발생).
  ChArUco 보드는 각 칸의 마커가 고유해서 이 문제가 원천적으로 없습니다.

생성 결과:
  - charuco_board.png: 화면 확인/디버그용 이미지
  - charuco_board_A4.pdf: 실제 크기(45mm 정사각형)로 인쇄 가능한 PDF
    (프린터 설정에서 반드시 "실제 크기" 또는 "100%"로 인쇄하세요.
     "용지에 맞추기"를 선택하면 스케일이 달라져 캘리브레이션이 다시 틀어집니다.)

인쇄 후 캘리퍼스로 정사각형 한 칸이 정확히 45mm인지 반드시 재확인하세요.

실행: python3 create_charuco_board.py
"""

import cv2
import numpy as np

# ============================================================
# 보드 스펙 - 기존 체스보드와 동일하게 유지 (내부 코너 5x3 상당)
# ============================================================
SQUARES_X = 6          # 가로 정사각형 개수 (내부 코너 5개가 나오도록)
SQUARES_Y = 4          # 세로 정사각형 개수 (내부 코너 3개가 나오도록)
SQUARE_LENGTH_M = 0.045   # 정사각형 한 칸, 45mm
MARKER_LENGTH_M = 0.033   # ArUco 마커 크기, 정사각형보다 작아야 함 (약 73%)
ARUCO_DICT = cv2.aruco.DICT_5X5_50  # 6x4=24칸 중 12개 마커면 충분하므로 50개짜리 사전이면 넉넉함

OUTPUT_PNG = "charuco_board.png"
OUTPUT_PDF = "charuco_board_A4.pdf"

# 인쇄 해상도 (DPI) - 300dpi면 인쇄 품질 충분
DPI = 300
MM_PER_INCH = 25.4


def mm_to_px(mm, dpi=DPI):
    return int(round(mm / MM_PER_INCH * dpi))


def main():
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
    board = cv2.aruco.CharucoBoard(
        (SQUARES_X, SQUARES_Y),
        SQUARE_LENGTH_M,
        MARKER_LENGTH_M,
        dictionary,
    )

    board_width_mm = SQUARES_X * SQUARE_LENGTH_M * 1000
    board_height_mm = SQUARES_Y * SQUARE_LENGTH_M * 1000

    img_w = mm_to_px(board_width_mm)
    img_h = mm_to_px(board_height_mm)

    # 여백(margin)을 0으로 둬서 정사각형 크기가 그대로 유지되도록 함
    board_img = board.generateImage((img_w, img_h), marginSize=0, borderBits=1)

    cv2.imwrite(OUTPUT_PNG, board_img)
    print(f"[완료] PNG 저장: {OUTPUT_PNG} ({img_w}x{img_h}px, {DPI}dpi)")
    print(f"       보드 전체 크기: {board_width_mm:.1f}mm x {board_height_mm:.1f}mm")

    # ----- A4 용지에 실제 크기로 배치한 PDF 생성 -----
    try:
        from PIL import Image
    except ImportError:
        print("\n[안내] PDF 생성을 위해 Pillow가 필요합니다: pip install Pillow")
        print("       PNG 파일은 이미 생성되었으니, 이미지 뷰어에서 '실제 크기'로 인쇄해도 됩니다.")
        return

    # A4: 210mm x 297mm. 보드가 270mm x 180mm로 세로(210x297)에는 안 들어가므로
    # 가로(landscape, 297x210)로 배치합니다.
    a4_w_px = mm_to_px(297)
    a4_h_px = mm_to_px(210)

    a4_canvas = Image.new("L", (a4_w_px, a4_h_px), color=255)
    board_pil = Image.fromarray(board_img)

    # 가운데 정렬 배치
    offset_x = (a4_w_px - img_w) // 2
    offset_y = (a4_h_px - img_h) // 2
    if offset_x < 0 or offset_y < 0:
        print("[경고] 보드 크기가 A4보다 큽니다. 정사각형 크기나 배열을 줄이세요.")
        return

    a4_canvas.paste(board_pil, (offset_x, offset_y))
    a4_canvas.save(OUTPUT_PDF, "PDF", resolution=DPI)

    print(f"[완료] PDF 저장: {OUTPUT_PDF} (A4, {DPI}dpi)")
    print("\n[중요] 인쇄 시 프린터 설정에서 반드시 다음을 확인하세요:")
    print("       - '실제 크기(100%)' 또는 '배율 없음'으로 인쇄 (용지에 맞추기 금지)")
    print("       - 인쇄 후 캘리퍼스로 정사각형 한 칸이 정확히 45.0mm인지 재확인")
    print("\n[다음 단계] 이 보드를 인쇄해서 기존 체스보드가 있던 자리에 동일하게 붙이고,")
    print("           collect_handeye_charuco.py로 데이터를 재수집하세요.")


if __name__ == "__main__":
    main()
