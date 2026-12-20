"""
verify_position_sanity.py

compute_handeye_charuco.py가 계산한 T_cam2gripper의 translation 성분을
물리 실측 기반 근사 위치(전방/위/좌측)와 비교해 기하학적으로 말이 되는지 검산한다.
verify_handeye_charuco.py의 "Unreachable point error" 원인 진단용 보조 스크립트.

*** 실행 전 반드시 채워야 하는 것 ***
1) T_CHARUCO_SOURCE: 아래 "T_cam2gripper 불러오기" 섹션 중 실제 상황에 맞는 방식 선택
2) AXIS_MAP 부호: 로봇 축(x,y,z) 중 어디가 +전방/+위/+좌측인지 확정 후 반영
   (zeus_keyboard_teleop.py로 각 축 +10mm jog 하면서 카메라가 어느 방향으로
    움직이는지 눈으로 확인하거나, Fusion 360 어셈블리 플랜지 좌표축을 읽을 것)
3) UNIT_SCALE: T_cam2gripper가 m 단위면 1000, mm 단위면 1
"""

import numpy as np

# ---------- 1) T_cam2gripper 불러오기 ----------
# 옵션 A: compute_handeye_charuco.py가 파일로 저장한 경우 (예: np.save 사용)
T_CHARUCO_PATH = "T_cam2gripper.npy"  # 실제 저장 경로로 수정
try:
    T_cam2gripper = np.load(T_CHARUCO_PATH)
except FileNotFoundError:
    # 옵션 B: 저장 안 하고 콘솔에 출력만 했다면, 그 4x4 행렬을 여기 직접 붙여넣기
    T_cam2gripper = np.array([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=float)  # <-- compute_handeye_charuco.py 실제 출력으로 교체

UNIT_SCALE = 1.0  # T_cam2gripper 단위가 m이면 1000으로 변경 (mm면 1 그대로)
t_charuco = T_cam2gripper[:3, 3] * UNIT_SCALE  # mm로 통일

# ---------- 2) 물리 실측 기반 근사 벡터 ----------
# 전방 95mm, 위 45mm, RGB 기준 좌측 14mm (실측값)
# 아래 순서/부호는 축 매핑 확정 후 반드시 수정할 것 — 지금은 자리표시자
AXIS_MAP_DONE = False  # 축 매핑 확정되면 True로 변경
t_physical = np.array([
    95.0,   # x: 전방 방향 축에 배치 (부호 확인 필요)
    45.0,   # y: 위 방향 축에 배치 (부호 확인 필요)
    14.0,   # z: 좌측 방향 축에 배치 (부호 확인 필요)
])

if not AXIS_MAP_DONE:
    print("[경고] 축 매핑(전방/위/좌측 → x/y/z 부호)이 아직 확정되지 않았습니다.")
    print("       zeus_keyboard_teleop.py로 jog 테스트 후 위 AXIS_MAP_DONE=True로 바꾸고 재실행하세요.\n")

# ---------- 3) 비교 ----------
diff = t_charuco - t_physical
norm = np.linalg.norm(diff)

print("t_charuco  (mm):", t_charuco)
print("t_physical (mm):", t_physical)
print("차이 diff  (mm):", diff)
print("norm       (mm):", round(norm, 2))

if norm < 10:
    print("→ 기하학적으로 타당한 범위 (10mm 이내)")
elif norm < 30:
    print("→ 경계선. 축 순서/부호 재확인 권장")
else:
    print("→ 크게 어긋남. T_cam2gripper 축 스왑 또는 부호 오류 의심")
