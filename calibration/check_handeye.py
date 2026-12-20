import numpy as np

# ============================================================
# 1. ChArUco Hand-Eye Calibration 결과
# ============================================================
# compute_handeye_charuco.py에서 실제로 출력된 4x4 행렬을 입력
#
# 예:
# T_cam2gripper = np.array([
#     [R11, R12, R13, tx],
#     [R21, R22, R23, ty],
#     [R31, R32, R33, tz],
#     [0,   0,   0,   1]
# ])

T_cam2gripper = np.array([
    [0, 0, 0, 0],  # 여기에 실제 값 입력
    [0, 0, 0, 0],
    [0, 0, 0, 0],
    [0, 0, 0, 1]
], dtype=float)


# ============================================================
# 2. ChArUco 결과의 Translation 추출
# ============================================================

t_charuco = T_cam2gripper[:3, 3]


# ============================================================
# 3. 실제 측정값
# ============================================================
# 단위: mm
#
# 아래 값은 "Gripper 원점 -> Camera 원점"의 벡터가
# Gripper 좌표계에서 어떻게 표현되는지를 넣어야 함.
#
# 현재 실제 측정:
# 전방 = 95 mm
# 위쪽 = 45 mm
#
# 좌우값은 현재 좌표계 확인 후 입력.

x_fwd = 95.0
y_up = 45.0
z_left = 0.0


t_physical = np.array([
    x_fwd,
    y_up,
    z_left
], dtype=float)


# ============================================================
# 4. 비교
# ============================================================

diff = t_charuco - t_physical
error_norm = np.linalg.norm(diff)


print("\n========================================")
print(" Hand-Eye Translation 검산")
print("========================================")

print("\n[ChArUco 결과]")
print("X :", t_charuco[0], "mm")
print("Y :", t_charuco[1], "mm")
print("Z :", t_charuco[2], "mm")

print("\n[실제 측정값]")
print("X :", t_physical[0], "mm")
print("Y :", t_physical[1], "mm")
print("Z :", t_physical[2], "mm")

print("\n[축별 차이]")
print("X 차이 :", diff[0], "mm")
print("Y 차이 :", diff[1], "mm")
print("Z 차이 :", diff[2], "mm")

print("\n[전체 Translation 오차]")
print("Norm :", error_norm, "mm")


# ============================================================
# 5. 간단한 판정
# ============================================================

if error_norm < 2:
    print("\n판정: 매우 양호")
elif error_norm < 5:
    print("\n판정: 사용 가능 범위")
elif error_norm < 10:
    print("\n판정: 오차가 큼 - 좌표계/측정 기준 확인 필요")
else:
    print("\n판정: 큰 오차 - 좌표계 또는 Hand-Eye 결과 재검토 필요")
