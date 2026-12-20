#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS2 노드: 실시간 RealSense 입력 -> GraspNet-baseline 추론 -> Open3D 시각화
-> top grasp를 로봇 베이스 좌표로 변환 -> 확인 후 실제 Pick & Place 실행.

전제:
  - realsense2_camera 노드가 align_depth.enable:=true 로 실행 중이어야 함
      (aligned_depth_to_color 토픽 없으면 depth_cb 콜백이 안 옴)
  - graspnet_venv 로 실행해야 함 (system-site-packages=true 로 rclpy/cv_bridge 상속됨,
    torch==1.11.0+cu113 로 pointnet2/knn_pytorch 확장 모듈과 ABI 맞음):
      ~/graspnet_venv/bin/python grasp_target_node_graspnet.py
  - CHECKPOINT_PATH 아래 실제 경로 확인 필요
  - 좌표변환을 쓰려면: tcp_server_zeus.py가 Tool1(TCP, 146mm) 활성 상태로 떠 있어야 함
    (ChArUco 캘리브레이션 조건과 동일해야 camera_base_transform.py 결과가 맞음).
    로봇 서버가 안 떠 있어도 노드 자체는 죽지 않고, 좌표변환만 건너뛰고
    시각화까지는 그대로 동작함.

workspace_mask 대체:
  demo.py 원본의 workspace_mask.png는 평면을 "제거"하는 게 아니라 관심영역(ROI)만
  잘라내는 마스크임 - 테이블 표면 점은 그대로 남김. GraspNet은 테이블+물체가 같이
  있는 입력으로 학습/평가된 모델이라, 테이블을 통째로 지우면 학습 분포에서 벗어나고
  collision_detection에 넘기는 cloud에서도 테이블이 빠져 실제 충돌 위험을 못 거르게 됨.
  그래서 이 노드는 "평면 제거"가 아니라 "테이블 footprint 안으로 영역 제한"을 함:
  RANSAC으로 테이블 평면을 찾아 그 inlier들의 XY 범위(+margin)를 구하고,
  그 범위 밖의 점만 제외함 (테이블+물체는 그대로 남고, 화강암 테두리처럼
  범위 밖의 배경만 빠짐).
  추가로 Z(카메라로부터의 거리) 상한도 둠 - 작업대 주변이 수직으로 떨어지는
  구조라, 그 낭떠러지 벽면이 top-down에 가까운 시야에서는 테이블 가장자리와
  비슷한 XY로 투영돼 XY 필터만으론 못 거름. 테이블 평균 거리보다 일정 마진
  이상 먼 점은 제외해서 이 문제를 보완함.
  주의: 카메라가 테이블을 거의 위에서 내려다보는 자세(top_down)를 전제로 한 근사임 -
  기울어진 자세(45_down 등)에서는 footprint/거리 계산이 부정확해질 수 있어 검증 필요.

좌표/rotation 변환:
  GraspNet은 카메라 좌표계 기준 3x3 rotation matrix + translation(m)을 줌.
  이걸 camera_base_transform.py(ChArUco handeye 결과)로 로봇 베이스 좌표로 옮김:
    - 위치: T_base_camera로 점 변환 (mm 단위로 맞춰서)
    - 회전: R_base_grasp = R_base_camera @ R_camera_grasp,
            그 다음 scipy의 'ZYX' intrinsic Euler 추출 -> (rz, ry, rx) deg.
            이 컨벤션이 camera_base_transform.py의 rot_zyx()(R = Rz@Ry@Rx)와
            수학적으로 동일함 (표준 항공우주 Euler 정의) - 손으로 공식 유도해서
            부호/축 실수할 위험을 피하려고 scipy 사용.
  Festo 그리퍼 최대 개폭(45mm)을 넘는 grasp는 애초에 후보에서 제외함.

수직 접근 게이트 + Z 안전 하한:
  경로 계획(모션 플래너)이 없어서, 로봇이 옆에서 파고드는 자세로 접근하면
  주변 물체/팔 자체와 충돌할 위험을 검증할 방법이 없음. 그래서 폭 필터를
  통과한 grasp 중 score 순으로 훑으면서, 접근축 기울기가 MAX_APPROACH_TILT_DEG
  이하이고 그리퍼 몸체/카메라 모델(GRIPPER_*)이 테이블·주변 점군과 간섭하지 않는
  후보만 채택함 (2026-09-29: 예전 Ry/Rx 오일러 허용범위 게이트를 대체).
  수직 후보가 하나도 없으면(= 옆에서 접근해야만 하는 물체) 실행하지 않고
  로그만 남김 - 이건 나중에 Move/Push 로직(물체를 밀거나 옮겨서 다시 위에서
  보이게 만드는 것)이 붙을 자리이고, 아직 미구현임.
  또한 오늘 SAM2 스크립트로 실제 로봇을 움직였을 때 목표 Z가 테이블보다
  더 파고들어 모터 과부하로 강제종료된 사고가 있었음 - 그 재발 방지로,
  테이블 평면의 베이스 좌표 Z보다 Z_SAFETY_MARGIN_MM 이상 아래로는
  못 내려가게 클리핑함.

사용:
  1. 실행하면 "live view" 창이 뜸
  2. SPACE 누르면 현재 프레임으로 GraspNet 추론 실행 (콘솔에 score 로그 출력)
  3. Open3D 창에 grasp 후보 시각화됨 (눈으로 확인 후 창을 닫으면 계속 진행)
  4. 로봇 서버 연결돼 있으면, 선택된 grasp의 계획(위치/자세)이 출력되고
     y/n 확인 프롬프트가 뜸. y 입력 시 실제로 Pick & Place 실행,
     끝나면 자동으로 홈 자세 복귀.
  5. ESC로 종료
"""

import os
import sys

import numpy as np
import cv2
import open3d as o3d
import torch
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

# ============================================================
# aruco_frame_localize 연동 (하이브리드 정합용)
# ============================================================
import json
import pickle
import cv2.aruco
try:
    from aruco_frame_localize import (
        load_camera_intrinsics,
        build_marker_object_points,
        estimate_camera_pose
    )
    CALIBRATION_FILE = "/home/rces/zeus/camera_calibration_charuco.pkl"
    ARUCO_DICT = cv2.aruco.DICT_4X4_50
    ARUCO_AVAILABLE = True
except ImportError:
    ARUCO_AVAILABLE = False
    print("[경고] aruco_frame_localize 모듈 로드 실패. 기존 Hand-Eye에 의존합니다.")

# ============================================================
# 설정값 - 실제 경로로 수정 필요
# ============================================================
GRASPNET_ROOT = "/home/rces/graspnet-baseline"
CHECKPOINT_PATH = os.path.join(GRASPNET_ROOT, "checkpoints", "checkpoint-rs.tar")
ZEUS_DIR = "/home/rces/zeus"
HANDEYE_JSON = os.path.join(ZEUS_DIR, "calibration_data_charuco", "handeye_result_zyx.json")

# --- 실측 폭 계산 (네트워크 width 예측 대체) ---
# 작고 고립된 단일 물체에서 네트워크의 width 예측이 실측 대비 1.5~1.7배
# 과대예측되는 게 반복 확인됨 (44mm 물체->75mm 예측, 32mm 물체->47.5mm 예측).
# GraspNet-1Billion 학습 데이터는 복잡한 다중 물체 씬 위주라, 이런 단순한 씬은
# 학습 분포에서 벗어난 입력일 가능성이 높음. 그래서 네트워크 예측값 대신
# point cloud에서 직접 측정한 폭을 그리퍼 필터링에 씀 (SAM2 스크립트가
# cv2.minAreaRect로 물체 윤곽을 직접 잰 것과 같은 원리, 3D 버전).
WIDTH_MEASURE_APPROACH_RANGE_M = 0.02   # 접근축 방향으로 이 범위 안의 점만 사용
WIDTH_MEASURE_CLOSING_AXIS_RANGE_M = 0.05  # 닫히는 방향(측정 대상 축)도 반드시 제한해야 함 -
                                             # 안 그러면 옆 테이블 표면까지 포함돼서 폭이
                                             # 테이블 크기 수준으로 뻥튀기되는 버그가 실측으로 확인됨.
                                             # ±5cm면 최대 100mm까지 측정 가능 - 45mm 임계값보다
                                             # 충분히 여유 있으면서 테이블 전체는 안 잡힘.
WIDTH_MEASURE_THIRD_AXIS_RANGE_M = 0.03  # 세 번째 축 방향 제한 (기존 2cm에서 상향 -
                                           # 32mm 코인 테스트에서 실측이 24mm로 과소평가된 것
                                           # 확인됨 - grasp 중심이 물체 중심에서 살짝 어긋나면
                                           # 진짜 최대폭 지점이 2cm 박스 밖으로 잘려나가서 생긴
                                           # 문제. 닫히는 축은 이미 5cm 제한이 있어 완전
                                           # 무제한은 아님.
WIDTH_MEASURE_MIN_POINTS = 5             # 이보다 점이 적으면 실측 실패로 간주
# 2026-09-29: max-min은 박스 안 떨어진 점 몇 개(허공 점/옆 물체 조각)에 폭이 통째로 부풀었음.
# grasp 중심에서 양쪽 바깥으로 훑으면서 처음 만나는 표면 덩어리까지만 쓰고, 그 뒤로 이 간격 이상
# 비는 곳이 나오면 거기서 끊음(중심과 첫 표면 사이의 빈 공간은 허용 - 옆면 두 개만 보이는 경우 보존).
WIDTH_MEASURE_GAP_M = 0.008
# 2026-10-06: 진단 전용(필터링에는 안 씀) - 실측 폭이 큰 후보가 "진짜 큰 물체"인지 "이빨 사이
# 틈이 WIDTH_MEASURE_GAP_M(8mm)보다 좁아서 다리처럼 이어진 것"인지 콘솔에서 바로 비교하려고 둠.
WIDTH_MEASURE_GAP_DIAG_M = 0.003

NUM_POINT = 20000
NUM_VIEW = 300
COLLISION_THRESH = 0.01   # demo.py 기본값과 동일. -1 주면 collision filter 끔(디버깅용)
VOXEL_SIZE = 0.01
PLANE_DIST_THRESHOLD_M = 0.015   # vision_processor_node.py 검증값 재사용
MIN_OBJECT_POINTS = 100          # 최종적으로 이보다 적으면 이 프레임 스킵
VOXEL_DOWNSAMPLE_M = 0.005       # 평면 검출 전 다운샘플 - 텍스처 depth 노이즈 평활화 (검증값)
WORKSPACE_MARGIN_M = 0.01        # 테이블 footprint에 더할 여유 (물체가 테이블 가장자리에
                                  # 걸쳐 있어도 안 잘리도록). 기존 3cm에서 낮춤 - margin이
                                  # 테이블 실제 가장자리를 넘어 바닥 일부를 포함시키는
                                  # 문제가 실측으로 확인됨. 필요시 조정.
DROPOFF_Z_MARGIN_M = 0.05        # 테이블 평균 거리(Z)에 더할 여유 - 이보다 먼 점은
                                  # 낭떠러지 벽면/바닥으로 간주해 제외. 테이블 자체의
                                  # depth 노이즈(수 mm~1cm)는 통과시키되, 실제로 훨씬
                                  # 먼(수 cm 이상 차이나는) 점은 걸러내는 값.
EDGE_GRADIENT_THRESHOLD_MM_PER_PX = 8.0  # 물체 경계에서 depth가 그림자 등으로
                                  # 곡선으로 흘러내리는 전이 구간(뚝 떨어지는 진짜
                                  # 경계 포함)을 걸러내기 위한 국소 기울기 임계값.
                                  # 평평한 표면은 픽셀당 이 값보다 훨씬 작은 변화만
                                  # 있어야 정상 - 이보다 크면 "불확실한 경계 픽셀"로
                                  # 보고 point cloud 생성 전에 제외함. 실측 폭이
                                  # 이런 전이 구간 점들 때문에 부풀려지는 문제와
                                  # GraspNet 자체 confidence 저하 둘 다에 대응.
# 2026-09-28: 엣지 필터가 depth 무효(0) 픽셀을 '깊이 0mm'로 취급해서, 무효 픽셀이 하나라도 옆에 있으면
# 멀쩡한 유효 픽셀까지 엣지로 잘라내던 문제 수정 (평평한 면에서도 무효 10%면 유효 픽셀의 55%, 30%면 86%가
# 삭제됨 - 어두운/검은 물체나 비스듬한 옆면처럼 depth가 성근 곳이 통째로 사라지는 원인). True면 무효 픽셀을
# '정보 없음'으로 보고 양쪽 이웃이 모두 유효할 때만 기울기를 잼. False면 예전 Sobel 방식.
EDGE_FILTER_IGNORE_INVALID = True
GRASP_LOG_TOP_K = 20              # score 상위 몇 개까지 위치를 콘솔에 출력할지 (출력만 - 실측 폭은 전부 잼)
# 2026-09-29: 예전엔 실측 폭을 상위 GRASP_LOG_TOP_K개만 재고 나머지는 1.5~1.7배 과대예측되는
# 네트워크 폭으로 필터링해서, 물체가 여럿이면 점수 낮은 작은 물체(큐브)의 grasp가 구조적으로 탈락했음.
MAX_CANDIDATES_TO_OFFER = 5       # 실행 후보로 사람이 직접 고를 수 있게 보여줄 최대 개수
MAX_CANDIDATES_PER_OBJECT = 2     # 물체별로 먼저 이만큼씩 자리를 보장(한 물체가 후보를 독식하지 않게)
GRASP_OBJECT_ASSIGN_DIST_M = 0.03 # grasp 중심이 물체 덩어리 점에서 이 거리 안이면 그 물체 소속
J6_SWING_WARN_DEG = 100.0         # IK는 풀려도 J6이 이 값보다 많이 돌아야 하면 경고 표시
                                   # (예전에 겪은 "J6이 180도 가까이 도는" 현상을 실행
                                   # 전에 미리 알 수 있게 함 - 자동 배제는 아니고 표시만).
GRIPPER_PHYSICAL_OPENING_MM = 49.0  # Festo EHPS-16-A-RA50 손가락 안쪽 실제 최대 개폭(공압이라 접근 시 항상 끝까지 열림).
                                    # 몸체 간섭 검사의 손가락 박스 위치에 씀.
GRIPPER_MAX_OPENING_MM = 47.0     # 파지 후보로 허용할 실측 폭 상한(필터). 2026-09-29: 45 -> 47 (원통 윗면 44mm 파지용).
                                   # 실제 개폭 49mm 대비 한쪽 최소 1mm 여유. 실측 폭은 합친 점군 기준이라 실제보다
                                   # 1~3mm 크게 나오는 경향(44mm 원통 -> 44.7~47mm 실측)이 있어 실제 여유는 보통 그보다 큼.
                                   # 단, 핸드아이/로봇 위치 오차는 이 여유에 반영되지 않음.

# --- 수직 접근 게이트 ---
# 경로 계획(모션 플래너)이 없는 상태라, 로봇 팔이 크게 꺾이거나 옆에서 파고드는
# 자세로 접근하면 주변 물체/팔 자체와 충돌할 위험을 우리가 검증할 방법이 없음.
# 그래서 "위에서 거의 수직으로 내려오는" 자세의 grasp만 허용하고, 그 외에는
# 실행하지 않고 로그만 남김. 나중에 Move/Push 로직이 이 "실행 안 함" 신호를
# 트리거로 쓸 예정.
# 기준값 갱신: 예전엔 SAM2 스크립트의 GRASP_RX=179.95(=run_pick_and_place의
# p_pick에서 그대로 가져온, 전혀 다른 workspace 위치용 값)를 참고했었음. 그 값은
# 실제 관측 자세와 약 180도 어긋나 있어서, SAM2 스크립트에서 hover까지는
# 가만히 있다가 파지 직전에 J6이 갑자기 180도 가까이 도는 버그의 원인이었음
# (SAM2 스크립트에서 관측 자세 그대로(Rz=179.33, Ry=0.95, Rx=178.47)로 고쳐서
# 해결됨). 여기 타겟값도 실제 관측 자세 기준으로 맞춤 - 이 GraspNet 노드가
# 나중에 실제로 로봇을 움직이게 되면 같은 문제가 재발하지 않도록.
#
# 허용 범위 90도로 완화 (2026-09 테스트): 물체 하나만 두고(주변 충돌 위험 제거)
# 실측 테스트 진행 조건으로, 그리퍼가 수직에서 최대 90도까지 기운 접근까지 허용.
# 여전히 남는 위험: 테이블 자체와의 충돌은 "물체 하나만 둔다"로 완화가 안 됨 -
# 얕은 각도로 접근하는 경로가 테이블 표면을 스칠 수 있음. Move/Push나 실제
# 경로계획(MoveIt) 없이는 이 위험 자체가 사라지지 않으므로, 매 실행마다
# descend_grasp까지 신중하게 지켜볼 것.
#
# 2026-09-29: 오일러(Ry/Rx) 허용범위 게이트를 '접근축 기울기'로 교체.
# 예전 값(Ry±90, Rx=178.47±90)은 ZYX 오일러에서 Ry가 원래 [-90,90]이라 Ry 조건은 아무것도 안
# 걸렀고, 둘을 합치면 "접근축이 아래를 향하기만 하면 됨(수직~수평 전부)"과 같은 의미였음 - 설정값만
# 봐서는 몇 도 제한인지 알 수 없었음. 이제 기울기 = 접근축과 월드 -Z 사이 각도로 직접 계산함.
# 이 값은 상한일 뿐이고, 실제로 얼마나 눕힐 수 있는지는 아래 GRIPPER_* 모델로 후보마다 테이블/주변
# 점군과의 간섭을 검사해서 결정함(물체가 없는 방향이면 더 눕혀도 통과, 테이블에 몸체가 닿으면 탈락).
MAX_APPROACH_TILT_DEG = 90.0

# --- 그리퍼/카메라 몸체 간섭 검사 (2026-09-29) ---
# GraspNet collision 필터는 GraspNet 기본 손가락 모양만 보고, Z 안전 하한은 TCP 한 점만 봄 -
# 기울어진 접근에서 그리퍼 본체/손목 카메라가 테이블이나 옆 물체에 닿는지는 아무도 안 봤음.
# 각 후보마다 아래 박스들을 최종 자세에 놓고, 접근 경로(아래 SWEEP)를 따라 쓸면서
#   (1) 테이블 평면보다 낮아지는지, (2) 점군 점이 박스 안에 들어오는지를 검사함.
# 박스 좌표계 = TCP 좌표계(mm): X=그리퍼 닫히는 방향, Y=제3축, Z=접근 방향(물체 쪽이 +).
# 즉 그리퍼 몸체는 Z가 음수(TCP 뒤쪽)에 있음.
# !!! 아래 치수는 실측값이 아님(자리표시값). 실제 Festo EHPS-16 + 어댑터 + D435 장착 위치를
# !!! 자로 재서 바꾸고 GRIPPER_GEOMETRY_MEASURED = True로 바꿀 것. 그 전까지는 매 실행 경고가 뜸.
GRIPPER_GEOMETRY_MEASURED = False
GRIPPER_CLEARANCE_CHECK = True
# 손가락 길이는 GRASP_INSERTION_DEPTH_MM(32mm)보다 길어야 함 - 짧으면 윗면 파지에서 손바닥(몸체 박스)이
# 물체 윗면에 닿는다고 판정돼 전부 탈락함. 지금까지 32mm 삽입으로 실제 파지가 됐으니 실제로도 더 김.
GRIPPER_FINGER_BOX = dict(         # 손가락 한 쪽(±X 대칭으로 2개 생성). 안쪽 면 = 실제 개폭(GRIPPER_PHYSICAL_OPENING_MM)/2
    # 2026-10-08 실측(손가락 앞/옆 스케치 기준): 앞에서 본 방향(닫히는 축) 전체 길이 4.8cm,
    # 가장 넓은 부분(윗 블록) 2.4cm - 아래로 갈수록 0.9cm로 좁아지고 끝이 굽어 들어가지만,
    # 박스 하나로는 그 단차를 못 담아서 가장 넓은 값을 그대로 씀(실제보다 두껍게 가정 = 안전한 쪽).
    # 옆에서 본 방향(깊이축) 전체 폭 1.6cm -> 절반.
    thickness_mm=24.0, length_mm=48.0, half_depth_mm=8.0)
GRIPPER_BODY_BOXES = [             # (이름, 중심 xyz mm, 반치수 xyz mm) - TCP 좌표계
    ("gripper_body", (0.0, 0.0, -95.5), (30.0, 22.0, 50.5)),    # 손가락 뿌리(-45)~플랜지(-146)
    ("camera", (0.0, 55.0, -120.0), (45.0, 13.0, 13.0)),         # D435(90x25x25) 장착 위치 - 실측 필요
]
GRIPPER_TABLE_CLEARANCE_MM = 5.0   # 몸체/카메라 박스가 테이블 평면 위로 최소 이만큼 떠 있어야 함
GRIPPER_CLOUD_MIN_POINTS = 5       # 박스 안 점이 이 개수 이상이면 간섭(점군 노이즈 몇 개는 허용)
GRIPPER_FINGER_IGNORE_BELOW_MM = 4.0  # 손가락 검사에선 테이블 높이 이 이하 점 무시(테이블은 평면 검사가 담당)
# 접근 경로 가정: pick_and_place가 grasp 자세 그대로 +LIFT_HEIGHT_MM 위에서 월드 Z로 내려온다고 가정
# (계획 출력의 '접근/후퇴 높이: +100mm'). 서버가 접근축 방향으로 들어가면 "approach"로 바꿀 것.
GRIPPER_SWEEP_MODE = "world_z"     # "world_z" | "approach" | "none"
GRIPPER_SWEEP_STEP_MM = 10.0

# --- Z 안전 하한 ---
# 오늘 SAM2 스크립트로 실제 로봇을 움직였을 때, 계산된 목표 Z가 테이블보다
# 더 파고들어서 모터 과부하로 강제종료된 사고가 있었음. 그 사고 재발 방지용 -
# 테이블 평면의 베이스 좌표 Z보다 이 마진 이상 아래로는 절대 허용하지 않음.
Z_SAFETY_MARGIN_MM = 5.0

# 경험적 TCP 삽입 깊이 보정 (Z 안전 하한과는 별개 문제) - "GRASP_Z_CORRECTION_MM"에서
# 이름을 바꿈: 예전엔 이 보정을 월드 Z에만 더했는데, 이건 수직 자세(접근축이
# 거의 월드 -Z)에서만 우연히 맞는 방식이었음. 빗각 파지에서 "그리퍼가 물체를
# 얕게 물어서 미끄러지는" 문제가 실측으로 확인됨 - 원인은 이 보정이 실제
# 삽입 방향(접근축)이 아니라 월드 Z로만 적용돼서, 각도가 클수록 실제 삽입
# 깊이가 부족해졌기 때문. 이제 이 값은 "접근축 방향으로 얼마나 더 깊이
# 넣을지"를 의미하고, 적용 시 그 순간의 접근축(R_base의 3번째 열, base 좌표계)
# 방향으로 투영해서 x,y,z 모두에 반영함 (수직이면 예전과 동일하게 동작함).
GRASP_INSERTION_DEPTH_MM = 32.0  # gg.depths를 못 쓸 때(값 없음/비정상)의 대체값으로만 남김
# 2026-10-06: 모든 후보에 32mm를 똑같이 쓰던 걸, GraspNet이 후보마다 이미 예측해서 주는
# depth 필드(17열 표현의 4번째 값 - "이 지점은 이만큼 들어가야 안정적으로 감싸진다"는 네트워크
# 자체 추정치)를 쓰도록 바꿈. 지금까지 이 값을 아예 안 읽고 버리고 있었음. 안전 범위로 clip:
# 하한은 너무 얕아서 손가락이 겉만 스치는 걸 막고, 상한은 GRIPPER_FINGER_BOX.length_mm(45mm)보다
# 작게 둬서 손바닥(몸체 박스)이 물체에 닿기 전에 멈추게 함(기존 32mm도 이 여유 안에서 실제로 파지됐음).
GRASP_INSERTION_DEPTH_MIN_MM = 32.0  # 2026-10-06: 20->32로 복원. 이 상수(구 GRASP_Z_CORRECTION_MM)의
# 예전 고정값 32mm는 실측으로 검증된 값이었고, 그 안엔 그리퍼 끝단-TCP 간 오프셋 오차 같은
# 하드웨어 보정까지 암묵적으로 흡수돼 있었을 가능성이 있음(SAM 스크립트의 "30mm" 보정과 같은 종류).
# GraspNet 자체 예측값으로 바꾸며 하한을 20mm까지 열어놨더니, 실측 실패 3건 중 2건이
# 정확히 그 예전 검증값(32mm) 밑(약 30mm)에서 났음 - GraspNet 예측이 하드웨어 오차까지
# 알아서 보정해주진 않으므로, 최소한 예전에 검증된 깊이 밑으로는 못 내려가게 바닥을 올림.
GRASP_INSERTION_DEPTH_MAX_MM = 43.0  # 2026-10-06: 40->43. 실측 실패 사례 중 하나가 정확히 이 천장(40mm)
# 에 눌린 채로도 깊이 부족이었음 - 손가락 길이(45mm)에서 2mm만 남기고 더 밀어붙여봄. 이 값을 늘려도
# gripper_clearance() 간섭 검사가 그 뒤에 그대로 돌아가므로, 실제로 몸체가 물체/테이블에 닿을 정도로
# 깊으면 자동으로 걸러짐(단, GRIPPER_GEOMETRY_MEASURED=False라 이 검사 자체는 아직 참고용).

# --- 절대 Z 안전 하한 (테이블 감지 실패 시에도 항상 적용되는 최후 방어선) ---
# 위 Z_SAFETY_MARGIN_MM은 "이번 프레임에서 감지한 테이블 높이" 기준이라, RANSAC
# 평면 검출 자체가 실패하면(현재 코드상 경고만 찍고 검사를 건너뜀) 하한이
# 완전히 사라짐. SAM2 스크립트는 감지 성공 여부와 무관하게 항상 걸리는 절대
# 상수 하한(TABLE_SAFE_MIN_Z_MM)을 별도로 뒀었는데 여기 빠져있었음 - 같은
# 물리적 테이블이므로 그 실측값을 그대로 재사용.
TABLE_SAFE_MIN_Z_MM = -8.0

# --- Pick & Place 실행 설정 ---
# 이 GraspNet 경로로는 아직 실제 로봇 실행을 한 번도 안 해봤으므로, SAM2
# 스크립트에서 첫 실행 때 썼던 것과 같은 가장 안전한 동작(옆으로 옮기지 않고
# 들었다가 제자리에 다시 내려놓기)으로 시작함. 검증되면 필요에 따라 조정.
PLACE_DX_MM = 0.0
PLACE_DY_MM = 0.0
LIFT_HEIGHT_MM = 100.0  # 10cm

# Pick & Place 끝나면(성공/실패 무관) 복귀할 관측 자세 - SAM2 스크립트와 동일한
# 물리적 홈 자세(같은 로봇/카메라 세팅이므로 재사용)
HOME_JOINTS = [-11.89952, -13.706528, -73.979425, -180.63, 90.632812, 78.742342]

# --- 다중시점 캡처(orbit) 설정 ---
# 단일 시점 카메라는 물체의 옆면을 원리적으로 거의 못 봄(카메라 광선과 거의
# 평행) - 물체 주위를 궤도 형태로 돌면서 여러 번 캡처하고, Hand-Eye 캘리브레이션
# 으로 이미 알고 있는 "그 순간 카메라가 베이스 기준 어디 있었는지"를 이용해
# 정합(ICP 등 없이 좌표변환만으로) 합치면 훨씬 완전한 형상을 얻을 수 있음.
# 물리적 위험(테이블/장애물 충돌)이 아직 검증 안 된 새 기능이라 SPACE(기존
# 단일 캡처)와 분리된 별도 키(M)로 붙임.
MULTIVIEW_TILT_DEG = 45.0                 # 수직에서 이만큼 기울여서 관측
MULTIVIEW_AZIMUTHS_DEG = [0, 90, 180, 270]  # 물체를 중심으로 도는 각도들
MULTIVIEW_HEIGHT_ABOVE_OBJECT_MM = 200.0  # 물체 위 관측 높이 (반경 = 높이 * tan(기울기))
MULTIVIEW_MERGE_VOXEL_M = 0.003           # 합친 point cloud 다운샘플 voxel 크기
STALE_FRAME_TABLE_Z_TOLERANCE_M = 0.15    # 기준(정면) 테이블 거리 대비 이 이상 차이나면
                                            # stale/잘못된 프레임으로 보고 재시도/제외

# 다중시점 병합에서 코너 마커 기반 카메라 자세(ws 프레임)를 쓸지 여부.
# D키 진단(2026-09-21) 결과: 마커 체인은 시점 간 보드 위치 편차 13~52mm / 회전 편차 6~12도,
# 핸드아이 체인은 5~21mm / 0.6~3.5도 - 마커 체인이 훨씬 불안정했고, 마커(ws)와 핸드아이(base)
# 사이 오프셋이 정면에서도 약 45mm / 4.8도, 시점마다 최대 50mm / 6.8도 변동함.
# 원인(마커 좌표/크기/검출 마커 수)이 확인되기 전까지 False(핸드아이만 사용)로 둠.
USE_MARKER_FOR_MERGE = False

# 핸드아이 오버라이드: refine_handeye_ba.py가 만든 T_cam2gripper_refined.npy(4x4, mm) 경로.
# None이면 기존 HANDEYE_JSON(CameraBaseTransform) 그대로 사용. 홀드아웃 재투영 오차가
# 실제로 개선됐을 때만 지정할 것.
HANDEYE_OVERRIDE_NPY = None

# 포인트클라우드 생성에 캘리브 pkl intrinsics(PKL)를 쓸지 여부 (False = RealSense 토픽 값(ROS)).
# 핸드아이/마커는 PKL 기준으로 만들어졌는데 클라우드만 ROS 값이라 서로 다른 K를 쓰는 상태였음.
# 단, aligned depth는 RealSense가 공장 K 기준으로 정렬한 것이라 PKL이 항상 맞다는 보장은 없음 ->
# M키 실행 시 출력되는 [평면 일관성] 수치로 True/False를 비교해서 결정할 것.
CLOUD_USE_PKL_INTRINSICS = False
# 2026-09-27: PKL로 전환해서 실측 비교했으나 [물체 일관성] 수치에 유의미한 개선이
# 없었음(오차 원인이 intrinsics 불일치가 아니라 시점별 부분 표면(occlusion) 차이로
# 판명됨) - RealSense가 자체적으로 정렬해주는 ROS 값으로 되돌림.

# --- 고정 시점(Fixed-view) 웨이포인트 설정 (2026-09-22 도입) ---
# look-at으로 매번 자세를 새로 계산하는 대신, 미리 잡아둔 5개의 완전히 고정된
# 관절각(J1~J6) 웨이포인트만 오간다. 자세가 항상 정확히 재현되므로:
#   - 시점 간 상대변환 T_c0_ck(k=1..4, front=c0 기준)를 calibrate_fixed_views_ba.py로
#     한 번만 정밀 캘리브해두면, 런타임에 마커 검출이나 핸드아이 역산이 전혀
#     필요 없어짐(ws/base 프레임 혼용 문제가 원천적으로 사라짐).
#   - 물체 위치를 따라가지 않으므로 다중시점이 보는 영역이 이 5개 시점의 공통
#     시야로 제한됨 - 대신 작업 공간이 좁아도 궤도 계산/IK 없이 안전하게 동작함.
# 웨이포인트는 W키로 실제 로봇을 원하는 자세로 jog한 뒤 캡처해서 저장한다.
FIXED_VIEW_NAMES = ["front", "az0", "az90", "az180", "az270"]
FIXED_VIEW_JOINTS_JSON = os.path.join(ZEUS_DIR, "fixed_view_joints.json")
FIXED_VIEW_TRANSFORMS_JSON = os.path.join(ZEUS_DIR, "fixed_view_transforms.json")  # calibrate_fixed_views_ba.py 결과물
# --- 다중시점 depth 기반 보정 (2026-09-27) ---
# 배경: T_c0_ck는 ChArUco 컬러 코너로 맞춘 값이라 재투영 오차는 1px대로 좋지만, depth 점군끼리는
# 한 번도 직접 맞춰본 적이 없음. 실측(F키): SPACE(front 단독)는 45mm 이하 grasp이 잘 나오는데
# 4시점을 합치면 폭이 부풀고(57~85mm), 기울어진 시점의 테이블 평면이 front보다 7~8mm 낮게 나옴.
# -> 매 F 실행마다 depth 점군으로 (1) 테이블 평면 일치 (2) 물체 윗면 중심 일치를 수행해서
#    시점을 front에 붙임. 실패하면 캘리브된 T_c0_ck 결과 그대로 사용(보정 안 함).
FIXED_VIEW_DEPTH_REFINE = True

# --- 시점당 depth 여러 장 중앙값 (2026-09-28) ---
# 시점마다 depth를 한 장만 쓰면 depth 노이즈(수 mm)와 깜빡이는 flying pixel이 그대로 점군에 들어가서
# 윗면 중심 추정과 폭 측정이 흔들림. 로봇이 정지한 뒤(대기 끝난 뒤) 들어오는 프레임 N장을 픽셀별
# 중앙값으로 합쳐서 노이즈를 줄임. DEPTH_MEDIAN_FRAMES = 1 이면 예전처럼 한 장만 사용.
DEPTH_MEDIAN_FRAMES = 15
DEPTH_MEDIAN_MIN_FRAMES = 5            # 이보다 적게 모이면 그냥 최신 한 장 사용
DEPTH_MEDIAN_TIMEOUT_S = 3.0           # 프레임 수집 최대 대기 시간
DEPTH_MEDIAN_MIN_VALID_RATIO = 0.5     # 이 비율 이상의 프레임에서 유효한 픽셀만 남김(깜빡이는 픽셀 제거)

# --- 정합 잔차 리포트 (보정에 쓰이지 않은 정보로 측정하는 독립 지표) ---
RESIDUAL_TEXTURE_CELL_M = 0.0025       # 테이블 무늬 지도 셀 크기
RESIDUAL_TEXTURE_HALF_M = 0.26         # 물체 중심에서 ±이 범위 안의 테이블 무늬 사용(코너 마커가 창 안에 들어오도록
                                       # 0.15에서 확대 - ChArUco 보드를 치워도 마커가 정렬 단서가 됨)
RESIDUAL_TEXTURE_H_BAND_M = 0.005      # 테이블 평면에서 ±이 높이 안의 점만 '테이블'로 사용
RESIDUAL_TEXTURE_SIGMA_CELLS = 2.0     # 점이 성글어서 생기는 구멍을 메우는 블러(셀 단위, 2셀=5mm)
DEPTH_REFINE_OBJ_MARGIN_M = 0.008      # front 테이블 평면 위로 이만큼 튀어나온 점을 '물체'로 봄
DEPTH_REFINE_OBJ_RADIUS_M = 0.07       # 물체 중심에서 면 내 이 반경 안의 점만 사용
DEPTH_REFINE_TOP_BAND_M = 0.004        # 물체 최고 높이(95%)에서 이 범위 안의 점 = 윗면
DEPTH_REFINE_MAX_TILT_DEG = 5.0        # 평면 기울기 보정이 이보다 크면 이상 -> 보정 중단
DEPTH_REFINE_MAX_LATERAL_MM = 40.0     # 면 내 보정량이 이보다 크면 이상 -> 평면 보정만 적용
# 2026-09-28 실측 로그로 확인된 결함 수정: 윗면 높이가 front와 33~51mm 다른(=다른 곳을 윗면으로 잡은)
# 시점에 윗면 기준 이동(28~36mm)을 그대로 적용해서 점군이 오히려 일그러짐.
DEPTH_REFINE_MAX_TOP_DH_M = 0.006      # 윗면 높이가 front와 이보다 다르면 '같은 면'이 아니라고 보고 윗면 기준 정렬 안 씀
DEPTH_REFINE_TEXTURE_MIN_CC = 0.6      # 테이블 무늬 정렬(ECC) 상관이 이보다 낮으면 신뢰 안 함
DEPTH_REFINE_FOOTPRINT_DILATE_M = 0.010  # 물체가 놓인 자리(+이 여유)는 무늬 정렬에서 제외
# 2026-09-29: 물체 여러 개일 때 물체별 이동 벡터를 그냥 평균내면, 한 쌍이 잘못 매칭돼도 티가 안 남.
# 강체 이동이면 모든 물체의 벡터가 같아야 하므로, 서로 이보다 다르면 잘못된 매칭이 섞인 것으로 봄
# (3개 이상이면 중앙값에서 먼 것만 빼고, 2개면 어느 쪽이 틀렸는지 모르니 윗면 정렬 자체를 기각).
DEPTH_REFINE_MULTI_OBJ_MAX_SPREAD_M = 0.006
DEPTH_REFINE_MULTI_OBJ_MATCH_DIST_M = 0.05

# --- 자유공간 카빙 (2026-09-29) ---
# 시점 합치기는 합집합이라 한 시점의 허공 점(스테레오 경계 '스커트', flying pixel)은 다른 시점이
# 그 자리를 비어 있다고 봤어도 그대로 남았음. 시점 i의 점 p를 시점 j 카메라로 투영했을 때 j가 그 근처
# 어디서도 p보다 CARVE_DEPTH_TOL_M 이상 앞의 표면을 못 봤다면(= p를 관통해서 뒤를 봤다면) p를 지움.
# j에서 depth 무효/가려짐이면 판정 안 함 -> 한 시점에서만 보이는 진짜 옆면은 안 지워짐.
# 허용 오차는 시점 간 정합 잔차보다 커야 함(작으면 진짜 모서리가 깎임) - 정합이 좋아지면 줄일 수 있음.
FREE_SPACE_CARVE = True
CARVE_DEPTH_TOL_M = 0.008       # 광선 방향 여유
CARVE_LATERAL_TOL_M = 0.006     # 옆 방향 여유(이 반경 안 픽셀 중 가장 가까운 표면으로 판정)
CARVE_MIN_VOTES = 1             # 이만큼의 시점이 관통을 확인하면 제거
# RealSense D435/D435i/D435f/D435if 최소 측정거리(데이터시트 Table 4-11, 깊이 스트림 해상도별).
# 이보다 가까운 곳은 depth가 무효(0)가 됨 - 카메라에 가까운 키 큰 물체 윗부분이 사라지는 원인 후보.
RS_MIN_Z_MM = (("1280x720", 280.0), ("848x480", 195.0))
FIXED_VIEW_DEBUG_SAVE = True           # F키 실행마다 시점별 점군을 ZEUS_DIR/f_debug/<시각>/ 에 저장(원인 추적용)
FIXED_VIEW_SETTLE_SEC = 3.0  # F키: 도착 후 캡처 전 최소 대기 시간(초, 벽시계 기준).
# 2026-09-29: 6.0 -> 3.0 (촬영 시간 단축). 이후 시점마다 depth 15장 중앙값 수집(~0.5초)이 더 붙음.
# 진동이 덜 가라앉은 채 찍히면 시점 간 정합이 나빠지므로, 줄인 뒤 [물체별 정합 잔차]/[depth 보정] 이동량이
# 6.0초 때보다 커지는지 비교해 볼 것.
FIXED_VIEW_DIAG_SETTLE_SEC = 6.0  # D키(재현성 진단)는 그대로 6초 - 예전 진단 결과와 비교 가능하게 유지
# 2026-09-27: 실측 로그로 확인된 버그 수정.
#   이전엔 "for _ in range(N): rclpy.spin_once(timeout_sec=0.1)" 식으로 스핀 "횟수"만
#   정해뒀는데, spin_once는 처리할 콜백(카메라가 20~30Hz로 계속 쏘는 이미지 메시지 등)이
#   이미 대기 중이면 timeout을 기다리지 않고 그 콜백 하나만 처리하고 즉시 반환한다.
#   그래서 카메라 스트림이 계속 들어오는 상황에선 40번(설계상 4.0초)을 다 돌아도 실제로는
#   0.5초 안팎에 끝나버림 - 이번 F키 실행 로그에서 4개 시점 모두 "이동 중..." 로그와
#   다음 캡처 로그 사이 간격이 0.5~0.6초였던 것으로 직접 확인됨(설계 의도 4.0초의 1/8
#   수준). 그 결과 이동 직후 흔들림이 덜 가라앉은 프레임을 캡처해서 포인트 클라우드가
#   부실했을 가능성이 큼. 아래 _settle()은 스핀 "횟수"가 아니라 실제 경과 시간을 재서
#   최소 이 시간만큼은 벽시계로 보장한다.


sys.path.append(os.path.join(GRASPNET_ROOT, 'models'))
sys.path.append(os.path.join(GRASPNET_ROOT, 'dataset'))
sys.path.append(os.path.join(GRASPNET_ROOT, 'utils'))
sys.path.append(ZEUS_DIR)  # camera_base_transform.py, zeus_client.py 이 폴더에 있음

from graspnet import GraspNet, pred_decode
from collision_detector import ModelFreeCollisionDetector
from data_utils import CameraInfo as GraspNetCameraInfo, create_point_cloud_from_depth_image
from graspnetAPI import GraspGroup

from grasp_experiment_logger import ExperimentLogger

try:
    from camera_base_transform import CameraBaseTransform
    from zeus_client import ZeusRobotClient
    ROBOT_MODULES_AVAILABLE = True
except ImportError as e:
    ROBOT_MODULES_AVAILABLE = False
    _robot_import_error = e


def get_net(checkpoint_path):
    net = GraspNet(input_feature_dim=0, num_view=NUM_VIEW, num_angle=12, num_depth=4,
                   cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01, 0.02, 0.03, 0.04],
                   is_training=False)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net.to(device)
    checkpoint = torch.load(checkpoint_path)
    net.load_state_dict(checkpoint['model_state_dict'])
    print("-> loaded checkpoint %s (epoch: %d)" % (checkpoint_path, checkpoint['epoch']))
    net.eval()
    return net, device


def rotation_matrix_to_zyx_deg(R):
    """3x3 rotation matrix -> (rz, ry, rx) deg, camera_base_transform.py의
    rot_zyx()(R = Rz @ Ry @ Rx, intrinsic Z-Y-X) 컨벤션과 동일.
    scipy의 'ZYX' intrinsic Euler 정의가 이 컨벤션과 수학적으로 같음
    (표준 항공우주 Euler 정의) - 손으로 유도해서 부호/축을 틀릴 위험을 피함."""
    rz, ry, rx = Rotation.from_matrix(R).as_euler('ZYX', degrees=True)
    return rz, ry, rx


def zyx_deg_to_rotation_matrix(rz_deg, ry_deg, rx_deg):
    """rotation_matrix_to_zyx_deg의 역변환. R = Rz @ Ry @ Rx."""
    return Rotation.from_euler('ZYX', [rz_deg, ry_deg, rx_deg], degrees=True).as_matrix()


def lookat_rotation_matrix(camera_pos_mm, target_pos_mm, up_hint=(0.0, 0.0, 1.0)):
    """카메라가 target을 정면으로 보도록 하는 회전행렬(base 좌표계).
    로봇 TCP 컨벤션(로컬 +Z = 접근/전방)에 맞춰, 반환 행렬의 3번째 열이
    camera_pos -> target_pos 방향이 되도록 구성."""
    camera_pos = np.asarray(camera_pos_mm, dtype=float)
    target_pos = np.asarray(target_pos_mm, dtype=float)
    forward = target_pos - camera_pos
    norm = np.linalg.norm(forward)
    if norm < 1e-6:
        raise ValueError("camera_pos와 target_pos가 너무 가까워 방향을 정할 수 없음")
    forward = forward / norm

    up_ref = np.asarray(up_hint, dtype=float)
    right = np.cross(up_ref, forward)
    if np.linalg.norm(right) < 1e-6:
        # forward가 up_hint와 거의 평행한 예외적인 경우 - 다른 기준축 사용
        up_ref = np.array([1.0, 0.0, 0.0])
        right = np.cross(up_ref, forward)
    right = right / np.linalg.norm(right)
    true_up = np.cross(forward, right)

    # 로컬 X=right, 로컬 Y=true_up, 로컬 Z=forward(접근/전방)
    R = np.column_stack([right, true_up, forward])
    return R


def compute_orbit_camera_pose_base(object_base_mm, tilt_deg, azimuth_deg, height_mm):
    """물체 주위 궤도상의 카메라 목표 위치(base, mm) + 자세(rz,ry,rx)를 계산.
    반환: (camera_pos_base_mm(np.array), (rz,ry,rx))."""
    radius_mm = height_mm * np.tan(np.radians(tilt_deg))
    az = np.radians(azimuth_deg)
    offset = np.array([radius_mm * np.cos(az), radius_mm * np.sin(az), height_mm])
    camera_pos = np.asarray(object_base_mm, dtype=float) + offset
    R = lookat_rotation_matrix(camera_pos, object_base_mm)
    rz, ry, rx = rotation_matrix_to_zyx_deg(R)
    return camera_pos, (rz, ry, rx)


def measure_grasp_width_m(cloud_points_m, translation_m, R_cam):
    """grasp 근처 point cloud에서 실측 폭(m)과, 그 실측값의 중점으로 재조정한 grasp 중심점을 계산.
    GraspNet 소스(utils/rotation.py의 viewpoint_params_to_matrix)와 dexnet
    컨벤션 확인 결과: rotation_matrix의 0번째 열=접근 방향, 1번째 열=그리퍼가
    닫히는(폭) 방향, 2번째 열=그 둘의 외적. 이 폭 방향 축으로 점들을 투영해서
    실제 물체 폭을 잰다 - 네트워크의 width 예측이 이 세팅에서 신뢰도가 낮아
    대체용으로 씀.

    2026-09-29 추가: translation은 그대로 두고 폭만 재던 게 실전에서 문제가 됐음
    (물체 폭 44mm, 그리퍼 최대개폭 45mm처럼 여유가 1mm뿐인 경우, GraspNet이 예측한
    중심이 실제 점군 폭의 중앙과 몇 mm만 어긋나도 한쪽 손가락이 먼저 닿아 충돌 위험 -
    실측 스크린샷에서 확인됨). 그래서 같은 마스크로 잰 최소/최대의 중점으로 grasp
    중심을 닫히는 축 방향으로 재조정해서 같이 반환함(접근/제3축 방향은 안 건드림 -
    그 방향은 원래 GraspNet 예측을 신뢰).

    2026-09-29: 폭 = max-min 대신 _contiguous_extent(중심에서 바깥으로 처음 만나는 표면 덩어리까지,
    그 뒤 WIDTH_MEASURE_GAP_M 이상 빈 곳에서 끊음) - 떨어진 허공 점/옆 물체 조각에 폭이 부푸는 것 방지.

    반환: (실측 폭 m, 재조정된 중심 m(3,), 제외된 바깥 점 수) - 측정 실패 시 (None, None, 0)."""
    approach_axis = R_cam[:, 0]
    closing_axis = R_cam[:, 1]
    third_axis = R_cam[:, 2]

    rel = cloud_points_m - translation_m
    approach_proj = rel @ approach_axis
    closing_proj = rel @ closing_axis
    third_proj = rel @ third_axis
    mask = ((np.abs(approach_proj) <= WIDTH_MEASURE_APPROACH_RANGE_M) &
            (np.abs(closing_proj) <= WIDTH_MEASURE_CLOSING_AXIS_RANGE_M) &
            (np.abs(third_proj) <= WIDTH_MEASURE_THIRD_AXIS_RANGE_M))

    if mask.sum() < WIDTH_MEASURE_MIN_POINTS:
        return None, None, 0

    closing_vals = closing_proj[mask]
    lo, hi = _contiguous_extent(closing_vals, WIDTH_MEASURE_GAP_M)
    n_dropped = int(((closing_vals < lo) | (closing_vals > hi)).sum())
    width_m = float(hi - lo)
    mid = float((hi + lo) / 2.0)
    center_m = translation_m + mid * closing_axis
    return width_m, center_m, n_dropped


def measure_grasp_width_diag_m(cloud_points_m, translation_m, R_cam, gap_m):
    """measure_grasp_width_m과 같은 마스크/축으로 폭만 다른 gap(끊김 허용 간격)으로 재서 비교용으로 씀.
    필터링/실행 판단에는 전혀 안 쓰임 - 콘솔 진단 출력 전용. 측정 실패 시 None."""
    approach_axis, closing_axis, third_axis = R_cam[:, 0], R_cam[:, 1], R_cam[:, 2]
    rel = cloud_points_m - translation_m
    mask = ((np.abs(rel @ approach_axis) <= WIDTH_MEASURE_APPROACH_RANGE_M) &
            (np.abs(rel @ closing_axis) <= WIDTH_MEASURE_CLOSING_AXIS_RANGE_M) &
            (np.abs(rel @ third_axis) <= WIDTH_MEASURE_THIRD_AXIS_RANGE_M))
    if mask.sum() < WIDTH_MEASURE_MIN_POINTS:
        return None
    lo, hi = _contiguous_extent((rel @ closing_axis)[mask], gap_m)
    return float(hi - lo)


def _contiguous_extent(vals, gap):
    """1D 값들(0 = grasp 중심)에서 중심 양쪽으로 바깥을 향해 훑으며, 처음 만나는 점부터 연속된
    (간격 <= gap) 덩어리의 끝까지를 범위로 반환. 중심~첫 점 사이 빈 공간은 끊지 않음.
    한쪽에 점이 없으면 반대쪽 덩어리만으로 범위를 정함. 반환 (lo, hi)."""
    v = np.sort(np.asarray(vals, dtype=np.float64))

    def run_end(s):  # s: 중심에서 바깥쪽으로 정렬된 거리(>=0)
        if len(s) == 0:
            return None, None
        br = np.where(np.diff(s) > gap)[0]
        return s[0], (s[br[0]] if len(br) else s[-1])

    pos_first, pos_end = run_end(v[v >= 0])
    neg_first, neg_end = run_end(-v[v < 0][::-1])
    if pos_end is None:
        return -neg_end, -neg_first
    if neg_end is None:
        return pos_first, pos_end
    return -neg_end, pos_end


# ==== DIAG HELPERS BEGIN ====
# ============================================================
# 진단 모드(D키) - 시점 간 보드 일관성 측정
#   ChArUco 보드는 테이블에 고정 -> 시점이 달라도 (베이스 or 마커 프레임 기준) 보드 위치/자세는
#   같아야 함. 그 편차 = 해당 좌표 체인(핸드아이 / 마커)의 오차.
#     HE 체인: T_base_board = T_base_cam(핸드아이) @ T_cam_board(PnP)
#     MK 체인: T_ws_board   = T_ws_cam(코너 마커)   @ T_cam_board(PnP)
#   추가로 T_ws_base = T_ws_cam(MK) @ inv(T_base_cam(HE)) 를 시점마다 구함:
#     - 상수(시점 불변)면 두 체인이 일관, 단 identity와 다르면 ws 프레임 != base 프레임
#     - 시점마다 변하면 두 체인 중 하나가 시점 의존 오차를 가짐
# ============================================================
DIAG_TILT_DEG = 35.0              # 진단용 기울기 (작업영역 이탈 완화를 위해 45 -> 35. 45로 올리면 도달 가능 방위가 줄어듦)
DIAG_HEIGHT_MM = 250.0            # 보드 위 관측 높이 (반경 = 높이*tan(기울기) ~ 175mm)
DIAG_AZIMUTHS_DEG = [0, 90, 180, 270]
DIAG_SETTLE_SPINS = 40            # 이동 후 대기 (0.1초 x 40 = 4초)
DIAG_OUT_ROOT = os.path.join(ZEUS_DIR, "diag_multiview")
DIAG_TARGET_BASE_MM = None        # None이면 정면 시점에서 검출한 보드 중심을 바라봄. 직접 지정: [x, y, z]
DIAG_POS_FLAG_MM = 5.0
DIAG_ROT_FLAG_DEG = 1.0
CHARUCO_SQUARES_XY = (6, 4)
CHARUCO_SQUARE_M = 0.045
CHARUCO_MARKER_M = 0.033
CHARUCO_DICT_ID = cv2.aruco.DICT_5X5_50

_CHARUCO_CACHE = {}


def _get_charuco():
    if "board" not in _CHARUCO_CACHE:
        dic = cv2.aruco.getPredefinedDictionary(CHARUCO_DICT_ID)
        board = cv2.aruco.CharucoBoard(CHARUCO_SQUARES_XY, CHARUCO_SQUARE_M, CHARUCO_MARKER_M, dic)
        _CHARUCO_CACHE["board"] = board
        _CHARUCO_CACHE["det"] = cv2.aruco.CharucoDetector(board)
    return _CHARUCO_CACHE["board"], _CHARUCO_CACHE["det"]


def charuco_pose_cam(gray, K, dist):
    """ChArUco 보드 PnP. 반환: (T_cam_board 4x4 [이동 mm], 재투영오차 px, 코너 수) 또는 None."""
    board, det = _get_charuco()
    corners, ids, _, _ = det.detectBoard(gray)
    if ids is None or len(ids) < 6:
        return None
    obj, img = board.matchImagePoints(corners, ids)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    reproj = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2, axis=1))))
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rvec)[0]
    T[:3, 3] = tvec.reshape(3) * 1000.0  # m -> mm
    return T, reproj, int(len(ids))


def board_center_in_board_frame_mm():
    """보드 좌표계(코너 원점 (0,0), m 단위 정의)에서 보드 중심 (mm, 동차좌표)."""
    return np.array([CHARUCO_SQUARES_XY[0] * CHARUCO_SQUARE_M * 500.0,
                     CHARUCO_SQUARES_XY[1] * CHARUCO_SQUARE_M * 500.0, 0.0, 1.0])


def _rot_diff_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(Rotation.from_matrix(Ra.T @ Rb).as_rotvec())))


def diag_report(views, intr_info=None, log=print):
    """views: list of dict(name, pose, tilt, T_bc(4x4,mm), boards{variant:(T_cb,reproj,n)}, T_ws_cam|None).
    'view_front'라는 이름의 시점을 탑다운 기준(ref)으로 사용. 반환: summary dict."""
    summ = {}
    log("\n" + "=" * 92)
    log("[진단 결과] 보드는 고정 -> 시점이 달라도 보드 위치/자세는 같아야 함 (mm / deg)")
    log("  체인 HE = 핸드아이 기반, MK = 코너 마커 기반. 변종 ROS = 카메라 토픽 intrinsics, PKL = 캘리브 pkl intrinsics")
    log("=" * 92)

    for vn in ("ROS", "PKL"):
        for chain in ("HE", "MK"):
            items = []
            for v in views:
                b = v["boards"].get(vn)
                if b is None:
                    continue
                if chain == "HE":
                    T_wb = v["T_bc"] @ b[0]
                elif v["T_ws_cam"] is not None:
                    T_wb = v["T_ws_cam"] @ b[0]
                else:
                    continue
                items.append((v, b, T_wb))
            if len(items) < 2:
                log(f"\n--- intrinsics={vn} / 체인={chain}: 유효 시점 {len(items)}개 (<2) - 비교 불가")
                continue
            ref = next((it for it in items if it[0]["name"] == "view_front"), items[0])
            P = np.array([it[2][:3, 3] for it in items])
            Rmean = Rotation.from_matrix(np.array([it[2][:3, :3] for it in items])).mean().as_matrix()
            Pmean = P.mean(axis=0)
            log(f"\n--- intrinsics={vn} / 체인={chain} (기준 시점: {ref[0]['name']}) ---")
            log(f"{'시점':<14}{'기울기°':>8}{'코너':>5}{'재투영px':>9}{'Δpos(기준)':>12}{'Δrot(기준)':>12}"
                f"{'Δpos(평균)':>12}{'Δrot(평균)':>12}")
            tilted_dp, tilted_dr = [], []
            for it, p in zip(items, P):
                v, b, T_wb = it
                dpf = float(np.linalg.norm(p - ref[2][:3, 3]))
                drf = _rot_diff_deg(ref[2][:3, :3], T_wb[:3, :3])
                dpm = float(np.linalg.norm(p - Pmean))
                drm = _rot_diff_deg(Rmean, T_wb[:3, :3])
                flag = " <--" if (dpf > DIAG_POS_FLAG_MM or drf > DIAG_ROT_FLAG_DEG) and v is not ref[0] else ""
                log(f"{v['name']:<14}{v['tilt']:>8.1f}{b[2]:>5d}{b[1]:>9.2f}{dpf:>12.2f}{drf:>12.2f}"
                    f"{dpm:>12.2f}{drm:>12.2f}{flag}")
                if v is not ref[0]:
                    tilted_dp.append(dpf)
                    tilted_dr.append(drf)
            summ[(vn, chain)] = dict(
                n=len(items),
                max_dp=max(tilted_dp) if tilted_dp else 0.0,
                max_dr=max(tilted_dr) if tilted_dr else 0.0)

    # --- 프레임 오프셋 T_ws_base = T_ws_cam(MK) @ inv(T_base_cam(HE)) ---
    offs = []
    for v in views:
        if v["T_ws_cam"] is None:
            continue
        T = v["T_ws_cam"] @ np.linalg.inv(v["T_bc"])
        rv = np.degrees(Rotation.from_matrix(T[:3, :3]).as_rotvec())
        offs.append((v["name"], T[:3, 3].copy(), rv, T[:3, :3].copy()))
    if offs:
        log("\n--- 프레임 오프셋 T_ws_base = T_ws_cam(마커) @ inv(T_base_cam(핸드아이)) ---")
        log("    (마커 프레임=베이스 프레임이고 두 체인이 정확하면 모든 시점에서 (0,0,0)")
        log(f"{'시점':<14}{'tx':>9}{'ty':>9}{'tz':>9}{'|t|':>9}{'rot|deg|':>10}")
        for name, t, rv, _ in offs:
            log(f"{name:<14}{t[0]:>9.1f}{t[1]:>9.1f}{t[2]:>9.1f}{np.linalg.norm(t):>9.1f}{np.linalg.norm(rv):>10.2f}")
        Ts = np.array([o[1] for o in offs])
        mean_t = Ts.mean(axis=0)
        spread = float(np.max(np.linalg.norm(Ts - mean_t, axis=1)))
        R_off_mean = Rotation.from_matrix(np.array([o[3] for o in offs])).mean()
        mean_rot = float(np.degrees(R_off_mean.magnitude()))
        rot_spread = float(max(_rot_diff_deg(R_off_mean.as_matrix(), o[3]) for o in offs))
        log(f"    평균 오프셋 |t|={np.linalg.norm(mean_t):.1f}mm, 평균 회전={mean_rot:.2f}deg / "
            f"시점 간 변동(최대 편차) 위치={spread:.1f}mm, 회전={rot_spread:.2f}deg")
        summ["offset"] = dict(mean_t=float(np.linalg.norm(mean_t)), mean_rot=mean_rot,
                              spread=spread, rot_spread=rot_spread, n=len(offs))

    # --- 판정 힌트 (휴리스틱) ---
    log("\n[판정 힌트] 자동 휴리스틱임 - 위 수치를 직접 보고 최종 판단할 것")
    he = summ.get(("ROS", "HE"))
    mk = summ.get(("PKL", "MK"))
    if he:
        if he["max_dp"] > DIAG_POS_FLAG_MM or he["max_dr"] > DIAG_ROT_FLAG_DEG:
            log(f"- 핸드아이 체인: 정면(탑다운) 대비 기울어진 시점에서 보드가 최대 {he['max_dp']:.1f}mm / "
                f"{he['max_dr']:.2f}deg 어긋남 -> 기울어진 자세에서 핸드아이 부정확 (탑다운 편중 캘리브 의심)")
        else:
            log(f"- 핸드아이 체인: 기울어진 시점에서도 최대 {he['max_dp']:.1f}mm / {he['max_dr']:.2f}deg 로 일관 "
                f"-> 핸드아이 자체는 문제 적음. 마커 혼용/intrinsics/depth 쪽을 의심")
    else:
        log("- 핸드아이 체인 판정 불가 (보드 검출 시점 부족)")
    if mk:
        if mk["max_dp"] > DIAG_POS_FLAG_MM or mk["max_dr"] > DIAG_ROT_FLAG_DEG:
            log(f"- 마커 체인: 최대 {mk['max_dp']:.1f}mm / {mk['max_dr']:.2f}deg 어긋남 -> 마커 기반 카메라 자세도 불안정")
        else:
            log(f"- 마커 체인: 최대 {mk['max_dp']:.1f}mm / {mk['max_dr']:.2f}deg 로 일관")
    if "offset" in summ:
        o = summ["offset"]
        if o["mean_t"] > 3.0 or o["mean_rot"] > 0.5:
            log(f"- 마커(ws) 프레임 != 베이스 프레임 (평균 오프셋 {o['mean_t']:.1f}mm / {o['mean_rot']:.2f}deg): "
                f"to_base_hybrid가 마커 검출 시점(ws)과 폴백 시점(base)을 섞으면 그 오프셋만큼 시점 간 어긋남 발생")
        if o["spread"] > DIAG_POS_FLAG_MM or o["rot_spread"] > DIAG_ROT_FLAG_DEG:
            log(f"- 오프셋이 시점마다 {o['spread']:.1f}mm / {o['rot_spread']:.2f}deg 변동 -> 핸드아이/마커/intrinsics 중 "
                f"하나가 시점 의존 오차를 가짐 (위 두 체인 중 더 일관된 쪽이 정확한 쪽)")
    return summ
def plane_fit_base(pts_m, dist_m=0.004, iters=400, max_pts=20000, seed=0):
    """numpy RANSAC 평면 피팅. 반환: (법선 n(z>0), d, inlier 비율, inlier 중심)  (n.p + d = 0, 단위 m)."""
    rng = np.random.default_rng(seed)
    P = np.asarray(pts_m, dtype=float)
    if len(P) > max_pts:
        P = P[rng.choice(len(P), max_pts, replace=False)]
    best_inl, best_cnt = None, -1
    for _ in range(iters):
        p0, p1, p2 = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        inl = np.abs((P - p0) @ (n / nn)) < dist_m
        c = int(inl.sum())
        if c > best_cnt:
            best_cnt, best_inl = c, inl
    Q = P[best_inl]
    c = Q.mean(axis=0)
    n = np.linalg.svd(Q - c, full_matrices=False)[2][2]
    if n[2] < 0:
        n = -n
    return n, float(-n @ c), best_cnt / len(P), c


def plane_consistency_report(clouds_base_m, labels, log=print):
    """시점별 클라우드(베이스 좌표계, m)에서 테이블 평면을 각각 피팅해서 시점 간 어긋남을 수치로 출력.
    - 수평 대비 기울기: 테이블이 수평이면 모든 시점에서 같아야 함
    - 기준(정면) 대비 각도/높이차: 정합이 맞으면 0"""
    fits = [plane_fit_base(p) for p in clouds_base_m]
    n0, d0, _, c0 = fits[0]
    x0, y0 = c0[0], c0[1]

    def z_at(n, d):
        return -(n[0] * x0 + n[1] * y0 + d) / n[2]

    z0 = z_at(n0, d0)
    log("\n[평면 일관성] 시점별 테이블 평면 (베이스 좌표계) - 정합이 맞으면 각도차/높이차가 0에 가까워야 함")
    log(f"{'시점':<8}{'수평대비기울기°':>15}{'정면대비각도°':>14}{'정면대비높이차mm':>17}{'inlier%':>9}")
    for lab, (n, d, frac, _) in zip(labels, fits):
        tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
        ang = float(np.degrees(np.arccos(np.clip(n @ n0, -1, 1))))
        log(f"{lab:<8}{tilt:>15.2f}{ang:>14.2f}{(z_at(n, d) - z0) * 1000.0:>17.1f}{frac * 100:>9.0f}"
            f"   (기준 XY=({x0 * 1000:.0f},{y0 * 1000:.0f})mm)")
    return fits


def object_consistency_report(merged_c0_points_m, labels, margin_m=0.01, log=print, tag=""):
    """이미 c0(front) 좌표계로 옮겨놓은 시점별 점들(merged_c0_points_m, m 단위)에서,
    front 자신의 테이블 평면 '하나'만 기준으로 모든 시점의 '물체(그 평면보다 카메라
    쪽으로 margin_m 이상 튀어나온 점)'를 동일한 잣대로 골라 중심을 비교한다.

    시점마다 자기 자신의 테이블 추정치로 독립적으로 물체를 판단하면(예: 오블리크
    시점에서 그리퍼/팔 일부를 물체로 잘못 집는 경우) 시점마다 완전히 다른 걸
    "물체"라 부르게 될 수 있어 비교 자체가 무의미해짐 - 그래서 기준을 front
    하나로 고정한다. 평면 일관성 체크는 평면과 나란한(XY) 어긋남을 구조적으로
    못 잡아내므로(평면 방정식이 그 방향 이동에 불변) 이 리포트가 그 사각을 메움."""
    if len(merged_c0_points_m) < 2:
        log("\n[물체 일관성] 시점이 2개 미만 - 비교 불가")
        return
    n0, d0, _, _ = plane_fit_base(merged_c0_points_m[0])
    if n0 @ np.zeros(3) + d0 < 0:  # front 카메라 원점(0,0,0)이 양의 방향에 오도록 부호 고정
        n0, d0 = -n0, -d0

    valid = []
    missing = []
    for lab, pts in zip(labels, merged_c0_points_m):
        mask = (pts @ n0 + d0) > margin_m
        if mask.sum() > 0:
            valid.append((lab, pts[mask].mean(axis=0) * 1000.0))
        else:
            missing.append(lab)
    if len(valid) < 2:
        log(f"\n[물체 일관성] 유효한 물체 중심이 2개 미만(margin={margin_m*1000:.0f}mm) - 비교 불가")
        return

    ref_lab, ref_c = valid[0]
    log(f"\n[물체 일관성{tag}] 시점별 물체(front 테이블 평면 기준 {margin_m*1000:.0f}mm 이상 튀어나온 점) "
        f"중심, front 카메라 좌표계 (mm)")
    log("  (평면 체크와 달리 XY 어긋남도 그대로 드러남 - 값이 크면 그만큼 시점마다 물체가 갈라져 보임)")
    log(f"{'시점':<8}{'x':>9}{'y':>9}{'z':>9}{f'{ref_lab}대비 거리':>14}")
    P = np.array([c for _, c in valid])
    for lab, c in valid:
        d = float(np.linalg.norm(c - ref_c))
        log(f"{lab:<8}{c[0]:>9.1f}{c[1]:>9.1f}{c[2]:>9.1f}{d:>14.1f}")
    pd = [float(np.linalg.norm(P[i] - P[j])) for i in range(len(P)) for j in range(i + 1, len(P))]
    log(f"  시점 쌍 간 최대 거리: {max(pd):.1f}mm / 평균: {float(np.mean(pd)):.1f}mm")
    if missing:
        log(f"  (이 기준으로 물체를 못 찾은 시점: {missing})")


def _plane_basis(n):
    a = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, a)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    return e1, e2


def _oriented_plane(pts_m):
    """테이블 평면 피팅. n은 카메라 쪽(위)을 향하고 d>0 (h = n.p + d 가 양수면 테이블 위)."""
    n, d, _, c = plane_fit_base(pts_m)
    if d < 0:
        n, d = -n, -d
    return n, d, c


def _find_object_center(pts_m, n, d, margin_m, radius_m):
    """테이블 위로 튀어나온 점들 중 가장 조밀한 곳에서 시작해 반복 수렴한 물체 중심(3D). 실패 시 None."""
    h = pts_m @ n + d
    cand = np.where(h > margin_m)[0]
    if len(cand) < 30:
        return None
    e1, e2 = _plane_basis(n)
    uv = np.c_[pts_m[cand] @ e1, pts_m[cand] @ e2]
    cell = 0.01
    keys = np.floor(uv / cell).astype(int)
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    center_uv = (uniq[np.argmax(counts)] + 0.5) * cell
    for _ in range(5):
        m = np.linalg.norm(uv - center_uv, axis=1) < radius_m
        if m.sum() < 30:
            return None
        center_uv = uv[m].mean(axis=0)
    sel = cand[np.linalg.norm(uv - center_uv, axis=1) < radius_m]
    return pts_m[sel].mean(axis=0)


def _object_mask(pts_m, n, d, center_m, margin_m, radius_m):
    h = pts_m @ n + d
    rel = pts_m - center_m
    inpl = rel - np.outer(rel @ n, n)
    return (h > margin_m) & (np.linalg.norm(inpl, axis=1) < radius_m), h


def _top_face(pts_m, mask, h, band_m):
    """물체 점들 중 최고 높이(95 percentile) 근처 점 = 윗면. 반환 (중심 3D, 높이, 점 수) 또는 None."""
    idx = np.where(mask)[0]
    if len(idx) < 30:
        return None
    hh = h[idx]
    h_top = float(np.percentile(hh, 95))
    sel = idx[hh >= h_top - band_m]
    if len(sel) < 15:
        return None
    return pts_m[sel].mean(axis=0), h_top, int(len(sel))


def _footprint_mask(pts_list, n, d, origin_m, e1, e2, half_m, cell_m, margin_m, dilate_m):
    """물체(테이블 평면 위로 margin_m 이상 튀어나온 점)가 차지하는 자리를 무늬 지도 격자 위에 표시하고
    dilate_m만큼 부풀림. 무늬 정렬에서 물체 자리(시점마다 다르게 보이는 곳)를 제외하는 데 씀."""
    size = int(round(2.0 * half_m / cell_m))
    m = np.zeros((size, size), np.uint8)
    for pts in pts_list:
        hi = pts[(pts @ n + d) > margin_m]
        if len(hi) == 0:
            continue
        rel = hi - origin_m
        ix = np.floor((rel @ e1 + half_m) / cell_m).astype(int)
        iy = np.floor((rel @ e2 + half_m) / cell_m).astype(int)
        ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
        m[iy[ok], ix[ok]] = 1
    k = 2 * int(round(dilate_m / cell_m)) + 1
    return cv2.dilate(m, np.ones((k, k), np.uint8)).astype(bool)


def _height_stats(pts_m, n, d, pivot_m, margin_m, radius_m):
    mask, h = _object_mask(pts_m, n, d, pivot_m, margin_m, radius_m)
    if mask.sum() == 0:
        return None
    hh = h[mask]
    return int(mask.sum()), float(np.median(hh)), float(np.percentile(hh, 95)), float(hh.max())


def count_object_clusters(pts_m, n, d, margin_m, cell_m=0.006, merge_cells=2, min_points=20):
    """테이블 평면 위로 margin_m 이상 튀어나온 점들을 면 위 격자에서 이어 붙여 '물체 덩어리' 개수를 셈.
    merge_cells만큼 부풀려서 몇 mm 떨어진 점끼리는 한 물체로 봄(간격 ~2*merge_cells*cell_m 이하).
    반환 (개수, 덩어리별 점 수 리스트). 윗면 기반 정렬은 물체가 1개일 때만 유효하므로 그 판정에 씀."""
    h = pts_m @ n + d
    hi = pts_m[h > margin_m]
    if len(hi) < min_points:
        return 0, []
    e1, e2 = _plane_basis(n)
    u, v = hi @ e1, hi @ e2
    ix = np.floor((u - u.min()) / cell_m).astype(int)
    iy = np.floor((v - v.min()) / cell_m).astype(int)
    W, H = int(ix.max()) + 1, int(iy.max()) + 1
    if W * H > 4_000_000:
        return 1, [len(hi)]
    img = np.zeros((H, W), np.uint8)
    img[iy, ix] = 1
    k = 2 * merge_cells + 1
    img = cv2.dilate(img, np.ones((k, k), np.uint8))
    ncomp, lab = cv2.connectedComponents(img)
    counts = np.bincount(lab[iy, ix], minlength=ncomp)[1:]
    sizes = sorted([int(c) for c in counts if c >= min_points], reverse=True)
    return len(sizes), sizes


def _find_clusters(pts_m, n, d, margin_m, cell_m=0.006, merge_cells=2, min_points=15):
    """count_object_clusters와 같은 격자+연결요소 방식이지만, 개수뿐 아니라 덩어리별
    포인트 마스크와 면내 중심(u,v)까지 돌려줌 - 물체별 윗면 정렬(다물체 매칭)에 씀."""
    h = pts_m @ n + d
    hi_idx = np.where(h > margin_m)[0]
    if len(hi_idx) < min_points:
        return []
    e1, e2 = _plane_basis(n)
    hp = pts_m[hi_idx]
    u, v = hp @ e1, hp @ e2
    u0, v0 = float(u.min()), float(v.min())
    ix = np.floor((u - u0) / cell_m).astype(int)
    iy = np.floor((v - v0) / cell_m).astype(int)
    W, H = int(ix.max()) + 1, int(iy.max()) + 1
    if W * H > 4_000_000:
        m = np.zeros(len(pts_m), dtype=bool)
        m[hi_idx] = True
        return [dict(mask=m, center_uv=np.array([u.mean(), v.mean()]), n=len(hi_idx))]
    img = np.zeros((H, W), np.uint8)
    img[iy, ix] = 1
    k = 2 * merge_cells + 1
    img = cv2.dilate(img, np.ones((k, k), np.uint8))
    ncomp, lab = cv2.connectedComponents(img)
    labels_per_pt = lab[iy, ix]
    clusters = []
    for c in range(1, ncomp):
        sel = labels_per_pt == c
        if int(sel.sum()) < min_points:
            continue
        full_mask = np.zeros(len(pts_m), dtype=bool)
        full_mask[hi_idx[sel]] = True
        clusters.append(dict(mask=full_mask, center_uv=np.array([u[sel].mean(), v[sel].mean()]),
                             n=int(sel.sum())))
    clusters.sort(key=lambda c: -c["n"])
    return clusters


def _top_face_from_mask(pts_m, mask, h, band_m, min_top_points=8):
    idx = np.where(mask)[0]
    if len(idx) < 15:
        return None
    hh = h[idx]
    h_top = float(np.percentile(hh, 95))
    sel = idx[hh >= h_top - band_m]
    if len(sel) < min_top_points:
        return None
    return pts_m[sel].mean(axis=0), h_top, int(len(sel))


def _match_clusters_1to1(front_items, view_clusters, max_dist_m):
    """front 물체(center_uv 보유)와 시점 덩어리를 면내 중심 거리 오름차순으로 1:1 매칭(greedy).
    front_items: [(front_idx, center_uv)]. 반환 {front_idx: (view_idx, 거리 m)}."""
    pairs = []
    for fi, fc in front_items:
        for vi, vc in enumerate(view_clusters):
            dist = float(np.linalg.norm(fc - vc["center_uv"]))
            if dist <= max_dist_m:
                pairs.append((dist, fi, vi))
    pairs.sort()
    used_f, used_v, out = set(), set(), {}
    for dist, fi, vi in pairs:
        if fi in used_f or vi in used_v:
            continue
        used_f.add(fi)
        used_v.add(vi)
        out[fi] = (vi, dist)
    return out


def _combine_object_shifts(vecs, max_spread_m):
    """물체별 면내 이동 벡터(강체라면 전부 같아야 함)를 합침.
    1개: 그대로. 2개: 서로 max_spread_m 이내면 평균, 아니면 어느 쪽이 틀렸는지 몰라 기각.
    3개 이상: 성분별 중앙값에서 max_spread_m/2 넘게 먼 것 제외 후 2개 이상 남으면 평균.
    반환 (벡터 또는 None, 사용한 인덱스 리스트, 최대 쌍간 거리 m)."""
    V = np.asarray(vecs, dtype=np.float64)
    if len(V) == 0:
        return None, [], 0.0
    spread = max((float(np.linalg.norm(V[a] - V[b])) for a in range(len(V)) for b in range(a + 1, len(V))),
                 default=0.0)
    if len(V) == 1:
        return V[0], [0], spread
    if spread <= max_spread_m:
        return V.mean(axis=0), list(range(len(V))), spread
    if len(V) == 2:
        return None, [], spread
    med = np.median(V, axis=0)
    keep = [k for k in range(len(V)) if np.linalg.norm(V[k] - med) <= max_spread_m / 2.0]
    if len(keep) < 2:
        return None, [], spread
    return V[keep].mean(axis=0), keep, spread


def _multi_object_top_alignment(front_clusters, front_tops, pts_s, n0, d0, margin_m, band_m,
                                max_dh_m, max_match_dist_m=None, max_spread_m=None):
    """물체가 여러 개일 때의 윗면 정렬. front의 물체 덩어리 각각을 이 시점(pts_s, 이미 평면 보정까지
    적용된 상태)의 덩어리와 1:1로 매칭해서 물체별 이동 벡터를 구하고, 벡터끼리 일치하는지 확인한 뒤 합친다.
    한 물체가 이 시점에서 안 보이면(가려짐) 그 물체만 빠짐.
    front_clusters/front_tops: front의 [_find_clusters 결과], [해당 윗면] (같은 순서, 실패 항목은 None).
    반환 dict: d_top(면내 벡터 m 또는 None), top_mm, n_matched, n_ok, n_top, per_obj(물체별 기록),
               spread_mm, used(합치는 데 쓴 물체 번호), reason(기각 사유 또는 None)"""
    max_match_dist_m = DEPTH_REFINE_MULTI_OBJ_MATCH_DIST_M if max_match_dist_m is None else max_match_dist_m
    max_spread_m = DEPTH_REFINE_MULTI_OBJ_MAX_SPREAD_M if max_spread_m is None else max_spread_m
    res = dict(d_top=None, top_mm=None, n_matched=0, n_ok=0, n_top=0, per_obj=[], spread_mm=None,
               used=[], reason=None)
    hs = pts_s @ n0 + d0
    view_clusters = _find_clusters(pts_s, n0, d0, margin_m)
    if not view_clusters:
        res["reason"] = "이 시점에서 물체 덩어리 없음"
        return res
    e1, e2 = _plane_basis(n0)
    items = [(k, fc["center_uv"]) for k, (fc, ft) in enumerate(zip(front_clusters, front_tops)) if ft is not None]
    match = _match_clusters_1to1(items, view_clusters, max_match_dist_m)
    vecs, owners, ntops = [], [], []
    for k, (fc, ft) in enumerate(zip(front_clusters, front_tops)):
        rec = dict(obj=k, n=fc["n"], match_mm=None, dh_mm=None, shift_uv_mm=None, status="front 윗면 없음")
        res["per_obj"].append(rec)
        if ft is None:
            continue
        if k not in match:
            rec["status"] = "매칭 안 됨(가려짐?)"
            continue
        vi, dist = match[k]
        res["n_matched"] += 1
        rec["match_mm"] = dist * 1000.0
        vt = _top_face_from_mask(pts_s, view_clusters[vi]["mask"], hs, band_m)
        if vt is None:
            rec["status"] = "시점 윗면 없음"
            continue
        c_top0, htop0, _ = ft
        c_topk, htopk, ntopk = vt
        rec["dh_mm"] = (htopk - htop0) * 1000.0
        if abs(htopk - htop0) > max_dh_m:
            rec["status"] = "높이 불일치"
            continue
        dv = c_top0 - c_topk
        dv = dv - (dv @ n0) * n0
        rec["shift_uv_mm"] = (float(dv @ e1) * 1000.0, float(dv @ e2) * 1000.0)
        rec["status"] = "사용 후보"
        res["n_ok"] += 1
        vecs.append(dv)
        owners.append(k)
        ntops.append(ntopk)
    if not vecs:
        res["reason"] = "높이까지 맞는 매칭 없음"
        return res
    d_top, used, spread = _combine_object_shifts(vecs, max_spread_m)
    res["spread_mm"] = spread * 1000.0
    res["used"] = [owners[u] for u in used]
    for u, k in enumerate(owners):
        if u not in used:
            res["per_obj"][k]["status"] = "제외(다른 물체와 이동량 불일치)"
        else:
            res["per_obj"][k]["status"] = "사용"
    if d_top is None:
        res["reason"] = (f"물체별 이동량이 서로 {spread*1000:.1f}mm 다름(허용 {max_spread_m*1000:.0f}mm) - "
                         "잘못된 매칭이 섞였을 수 있어 윗면 정렬 기각")
        return res
    res["d_top"] = d_top
    res["top_mm"] = float(np.linalg.norm(d_top) * 1000.0)
    res["n_top"] = int(sum(ntops[u] for u in used))
    return res


def refine_views_with_depth(clouds_c0_m, labels, log=print, colors_list=None):
    """clouds_c0_m[0]=front. 나머지 시점을 front에 depth 점군으로 붙인다.
      1) 테이블 평면 일치(기울기+높이 3자유도): 시점 평면 법선을 front 법선에 맞추는 회전(물체 중심 기준)
         + 법선 방향 이동
      2) 면 내 이동(2자유도) - 우선순위:
         a. 테이블 무늬(ChArUco/마커) 정렬(ECC): 물체와 무관해서 가림/높이 모호성에 안 흔들림.
            colors_list가 있고 상관이 DEPTH_REFINE_TEXTURE_MIN_CC 이상일 때 사용. 물체 자리는 제외.
         b. 물체 윗면 중심 정렬: 윗면 높이가 front와 DEPTH_REFINE_MAX_TOP_DH_M 안으로 일치할 때만 사용
            (다른 곳을 윗면으로 잡은 경우를 걸러냄).
         c. 둘 다 안 되면 평면 보정만 적용.
      a와 b가 둘 다 되면 두 이동량 차이를 로그로 남겨 교차검증.
    반환: (보정된 리스트, info 리스트)"""
    margin, radius = DEPTH_REFINE_OBJ_MARGIN_M, DEPTH_REFINE_OBJ_RADIUS_M
    band = DEPTH_REFINE_TOP_BAND_M
    cell = RESIDUAL_TEXTURE_CELL_M
    out = list(clouds_c0_m)
    infos = [None] * len(clouds_c0_m)

    pts0 = clouds_c0_m[0]
    n0, d0, _ = _oriented_plane(pts0)
    pivot = _find_object_center(pts0, n0, d0, margin, radius)
    if pivot is None:
        log("\n[depth 보정] front에서 물체를 못 찾음 - 보정 건너뜀")
        return out, infos
    mask0, h0 = _object_mask(pts0, n0, d0, pivot, margin, radius)
    top0 = _top_face(pts0, mask0, h0, band)
    e1, e2 = _plane_basis(n0)
    front_clusters = _find_clusters(pts0, n0, d0, margin)
    n_obj = len(front_clusters)
    obj_sizes = [c["n"] for c in front_clusters]
    multi_obj = n_obj > 1
    front_tops = ([_top_face_from_mask(pts0, c["mask"], h0, band) for c in front_clusters]
                 if multi_obj else [])
    h_piv = float(pivot @ n0 + d0)
    pivot_table = pivot - h_piv * n0

    use_tex = colors_list is not None
    img0 = valid0 = None
    kw = dict(n=n0, d=d0, origin_m=pivot, e1=e1, e2=e2, half_m=RESIDUAL_TEXTURE_HALF_M, cell_m=cell,
              h_band_m=RESIDUAL_TEXTURE_H_BAND_M, sigma_cells=RESIDUAL_TEXTURE_SIGMA_CELLS)

    def gray_of(c):
        return np.asarray(c, dtype=np.float64).mean(axis=1)

    if use_tex:
        img0, valid0 = _plane_texture_map(pts0, gray_of(colors_list[0]), **kw)
        use_tex = img0 is not None

    log("\n[depth 보정] 각 시점을 front 테이블 평면 + 면내 이동에 맞춤 (front 기준)")
    hs0 = _height_stats(pts0, n0, d0, pivot, margin, radius)
    log(f"  front 물체 {n_obj}개 감지(점 수 {obj_sizes})"
        + (" - 물체별로 윗면을 매칭해서 정렬(가려진 물체는 매칭에서 빠짐). "
           "무늬 정렬이 되면 그쪽을 우선 사용" if multi_obj else ""))
    if hs0 is not None:
        log(f"  물체점 높이(중앙/95%/최대): front n={hs0[0]} {hs0[1]*1000:.0f}/{hs0[2]*1000:.0f}/{hs0[3]*1000:.0f}mm")
    if top0 is not None:
        log(f"  front 윗면(기준): 높이 {top0[1]*1000:.1f}mm, 점 {top0[2]}개")
    else:
        log("  front 윗면 못 찾음 - 윗면 기준 정렬은 사용 안 함(무늬 정렬만)")
    log(f"{'시점':<8}{'단계':<11}{'기울기°':>8}{'높이이동':>9}{'무늬mm':>8}{'cc':>5}{'윗면mm':>8}{'윗면높이차':>10}"
        f"{'윗면점':>7}{'두방법차':>8}   물체점높이(중앙/95%/최대)")
    for i in range(1, len(clouds_c0_m)):
        lab = labels[i]
        pts = clouds_c0_m[i]
        info = dict(stage="skip", tilt_deg=None, dz_mm=None, lateral_mm=None, dtop_mm=None, n_top=0,
                    method=None)
        infos[i] = info
        try:
            nk, dk, ck = _oriented_plane(pts)
            cosang = float(np.clip(nk @ n0, -1.0, 1.0))
            tilt = float(np.degrees(np.arccos(cosang)))
            info["tilt_deg"] = tilt
            if tilt > DEPTH_REFINE_MAX_TILT_DEG:
                info["stage"] = "skip(기울기과대)"
                log(f"{lab:<8}{info['stage']:<11}{tilt:>8.2f}")
                continue
            axis = np.cross(nk, n0)
            sa = float(np.linalg.norm(axis))
            R = (Rotation.from_rotvec(axis / sa * np.arctan2(sa, cosang)).as_matrix()
                 if sa > 1e-9 else np.eye(3))
            pts_s = (pts - pivot) @ R.T + pivot
            ck_s = (ck - pivot) @ R.T + pivot
            dz = float((-(n0 @ ck_s)) - d0)
            pts_s = pts_s + dz * n0
            info["dz_mm"] = dz * 1000.0

            # (a) 테이블 무늬 정렬
            d_tex, cc, tex_mm = None, None, None
            if use_tex:
                imgk, validk = _plane_texture_map(pts_s, gray_of(colors_list[i]), **kw)
                if imgk is not None:
                    foot = _footprint_mask([pts0, pts_s], n0, d0, pivot, e1, e2, RESIDUAL_TEXTURE_HALF_M,
                                           cell, margin, DEPTH_REFINE_FOOTPRINT_DILATE_M)
                    r = _texture_shift(img0, valid0 & ~foot, imgk, validk & ~foot)
                    if r is not None:
                        tx, ty, cc = r
                        if cc >= DEPTH_REFINE_TEXTURE_MIN_CC:
                            d_tex = -(tx * e1 + ty * e2) * cell
                            tex_mm = float(np.linalg.norm(d_tex) * 1000.0)

            # (b) 물체 윗면 정렬 - 높이가 front와 일치할 때만
            d_top, top_mm, dh_mm, ntop = None, None, None, 0
            n_match_obj = n_ok_obj = 0
            mres = None
            if multi_obj:
                mres = _multi_object_top_alignment(
                    front_clusters, front_tops, pts_s, n0, d0, margin, band,
                    DEPTH_REFINE_MAX_TOP_DH_M)
                d_top, top_mm, ntop = mres["d_top"], mres["top_mm"], mres["n_top"]
                n_match_obj, n_ok_obj = mres["n_matched"], mres["n_ok"]
            else:
                maskk, hk = _object_mask(pts_s, n0, d0, pivot, margin, radius)
                topk = _top_face(pts_s, maskk, hk, band)
                if topk is not None and top0 is not None:
                    c_topk, htopk, ntop = topk
                    dh_mm = (htopk - top0[1]) * 1000.0
                    if abs(htopk - top0[1]) <= DEPTH_REFINE_MAX_TOP_DH_M:
                        dv = top0[0] - c_topk
                        d_top = dv - (dv @ n0) * n0
                        top_mm = float(np.linalg.norm(d_top) * 1000.0)
            info["dtop_mm"], info["n_top"] = dh_mm, ntop

            # 선택
            method, d_apply = None, None
            if d_tex is not None and tex_mm <= DEPTH_REFINE_MAX_LATERAL_MM:
                method, d_apply = "tex", d_tex
            elif d_top is not None and top_mm <= DEPTH_REFINE_MAX_LATERAL_MM:
                method, d_apply = "top", d_top
            both = (f"{np.linalg.norm(d_tex - d_top)*1000:.1f}" if (d_tex is not None and d_top is not None) else "-")
            hs = _height_stats(pts_s, n0, d0, pivot, margin, radius)
            hs_s = f"n={hs[0]} {hs[1]*1000:.0f}/{hs[2]*1000:.0f}/{hs[3]*1000:.0f}mm" if hs is not None else "-"
            stage = {"tex": "plane+tex", "top": "plane+top", None: "plane_only"}[method]
            out[i] = pts_s + (d_apply if d_apply is not None else 0.0)
            info["stage"], info["method"] = stage, method
            # 보정 변환 기록(로그 저장/굽기용): p' = R(p - pivot) + pivot + dz*n0 + d_apply  (front 좌표계, m)
            info.update(R=R.tolist(), pivot=pivot.tolist(), pivot_table=pivot_table.tolist(),
                        n0=n0.tolist(), dz_m=dz, cc=cc,
                        d_apply=(d_apply.tolist() if d_apply is not None else [0.0, 0.0, 0.0]))
            info["lateral_mm"] = (float(np.linalg.norm(d_apply) * 1000.0) if d_apply is not None else None)
            log(f"{lab:<8}{stage:<11}{tilt:>8.2f}{dz*1000:>9.1f}"
                f"{(f'{tex_mm:.1f}' if tex_mm is not None else '-'):>8}"
                f"{(f'{cc:.2f}' if cc is not None else '-'):>5}"
                f"{(f'{top_mm:.1f}' if top_mm is not None else '-'):>8}"
                f"{(f'{dh_mm:+.1f}' if dh_mm is not None else '-'):>10}"
                f"{ntop:>7}{both:>8}   {hs_s}")
            if d_tex is not None and d_top is not None and float(np.linalg.norm(d_tex - d_top)) > 0.012:
                used = {"tex": "무늬 정렬", "top": "윗면 정렬", None: "평면 보정만"}[method]
                log(f"         ! {lab}: 무늬 정렬과 윗면 정렬 이동량이 12mm 넘게 다름 - "
                    f"실제 적용값: {used}"
                    + (f" (무늬 정렬은 {tex_mm:.1f}mm로 과대 - 안전장치로 기각됨)"
                       if method == "top" and tex_mm is not None else ""))
            if multi_obj:
                log(f"         (물체 매칭(1:1): 전체 {n_obj}개 중 {n_match_obj}개 위치 매칭, {n_ok_obj}개 높이 일치, "
                    f"{len(mres['used'])}개 사용"
                    + (f", 물체간 이동량 차 {mres['spread_mm']:.1f}mm" if mres["spread_mm"] is not None else "")
                    + (f" - {mres['reason']}" if mres["reason"] else "") + ")")
                for rec in mres["per_obj"]:
                    sh = rec["shift_uv_mm"]
                    m_s = "-" if rec["match_mm"] is None else f"{rec['match_mm']:.0f}mm"
                    h_s = "-" if rec["dh_mm"] is None else f"{rec['dh_mm']:+.1f}mm"
                    v_s = "-" if sh is None else f"({sh[0]:+.1f},{sh[1]:+.1f})mm"
                    log(f"           물체#{rec['obj']}(점 {rec['n']}): 매칭거리 {m_s}, 윗면높이차 {h_s}, "
                        f"이동(e1,e2) {v_s} -> {rec['status']}")
            elif d_top is None and dh_mm is not None:
                log(f"         ! {lab}: 윗면 높이가 front와 {dh_mm:+.1f}mm 달라 윗면 기준 정렬은 쓰지 않음")
            if method is None:
                log(f"         ! {lab}: 면내 정렬 근거가 없어 평면 보정만 적용(무늬 상관 부족"
                    f"{', 매칭된 물체 없음' if multi_obj else ''}) - 이 시점은 캘리브의 면내 오차가 그대로 남음")
        except Exception as e:
            log(f"{lab:<8}{'error':<11}  ({e}) - 이 시점은 보정 없이 사용")
    return out, infos


def depth_gradient_valid_only(depth_mm, valid):
    """픽셀별 '유효한 이웃과의 최대 depth 변화율'(mm/px). 무효(0) 픽셀은 '깊이 0'이 아니라 '정보 없음'으로
    취급 - 8방향 이웃 중 유효한 이웃과의 차이만 비교(대각선은 거리 1.41배 보정).
    * 구멍 옆 유효 픽셀이 경계로 오인돼 지워지지 않음(어두운 물체/비스듬한 옆면 보존).
    * 유효한 이웃과 depth가 크게 다른 픽셀은 구멍이 옆에 있어도 경계로 잡힘 - 물체 경계 옆의 무효 띠 때문에
      떠 있는 점(flying pixel)이 통과하던 문제를 막음(중심차분 방식은 한쪽 이웃이 무효면 그 축을 0으로
      두어 이런 점을 못 잡았음. 합성 검증: 주입한 flying pixel 제거율 2% -> 100%).
    경사 s mm/px인 매끈한 면에서는 대략 s(대각선 이웃 포함 최대 s)를 반환하므로 임계값 의미는 예전과 같음."""
    d = np.asarray(depth_mm, dtype=np.float32)
    H, W = d.shape
    P = np.pad(d, 1)
    Pv = np.pad(valid, 1)
    g = np.zeros((H, W), dtype=np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            nb = P[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
            nbv = Pv[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
            dist = 1.0 if (dy == 0 or dx == 0) else 1.41421356
            np.maximum(g, np.where(valid & nbv, np.abs(d - nb) / dist, 0.0), out=g)
    return g


def edge_filter_loss_stats(depth_mm, valid, thr):
    """엣지 필터가 유효 depth 픽셀을 얼마나 잘라내는지: 예전 방식(Sobel, 무효=0mm 취급) vs 무효 무시 방식.
    '성근 영역'(5x5 안 유효 비율 80% 미만)만 따로 보면 어두운 물체/비스듬한 면에서의 손실이 드러남."""
    d = depth_mm.astype(np.float32)
    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    g_old = np.sqrt(gx ** 2 + gy ** 2) / 8.0
    g_new = depth_gradient_valid_only(d, valid)
    nv = int(valid.sum())
    if nv == 0:
        return None
    rem_old = valid & (g_old > thr)
    rem_new = valid & (g_new > thr)
    dens = cv2.blur(valid.astype(np.float32), (5, 5))
    sparse = valid & (dens < 0.8)
    ns = int(sparse.sum())
    return dict(valid=nv,
                old_pct=100.0 * rem_old.sum() / nv, new_pct=100.0 * rem_new.sum() / nv,
                sparse=ns,
                sparse_old_pct=(100.0 * (rem_old & sparse).sum() / ns if ns else None),
                sparse_new_pct=(100.0 * (rem_new & sparse).sum() / ns if ns else None))


def median_depth_stack(frames, min_valid_ratio=0.5):
    """frames: uint16 depth 프레임 리스트(mm, 0=무효). 픽셀별 중앙값(무효 제외)을 반환.
    유효 프레임 비율이 min_valid_ratio 미만인 픽셀은 0(무효) - 깜빡이는 경계 픽셀 제거."""
    stack = np.stack(frames, axis=2)                     # (H, W, N)
    n = stack.shape[2]
    valid = stack > 0
    cnt = valid.sum(axis=2)
    big = np.where(valid, stack, np.uint16(65535))
    big.sort(axis=2)                                     # 유효값이 앞쪽, 무효(65535)가 뒤쪽
    idx = np.clip((cnt - 1) // 2, 0, n - 1)
    med = np.take_along_axis(big, idx[..., None], axis=2)[..., 0]
    need = max(1, int(np.ceil(n * min_valid_ratio)))
    return np.where(cnt >= need, med, 0).astype(np.uint16)


def _top_face_points(pts_m, n, d, pivot_m, margin_m, radius_m, band_m):
    mask, h = _object_mask(pts_m, n, d, pivot_m, margin_m, radius_m)
    idx = np.where(mask)[0]
    if len(idx) < 30:
        return None
    hh = h[idx]
    h_top = float(np.percentile(hh, 95))
    sel = idx[hh >= h_top - band_m]
    if len(sel) < 15:
        return None
    return pts_m[sel], h_top


def _plane_texture_map(pts_m, gray, n, d, origin_m, e1, e2, half_m, cell_m, h_band_m, sigma_cells):
    """테이블 평면 근처 점들의 밝기를 평면 좌표(u,v) 격자에 모아 지도로 만듦.
    점이 성글어서(수 mm 간격) 생기는 빈 셀은 정규화 컨볼루션(블러(합)/블러(개수))으로 메움.
    반환: (밝기 지도, 유효 마스크)."""
    h = pts_m @ n + d
    sel = np.abs(h) < h_band_m
    size = int(round(2.0 * half_m / cell_m))
    if sel.sum() < 100:
        return None, None
    rel = pts_m[sel] - origin_m
    ix = np.floor((rel @ e1 + half_m) / cell_m).astype(int)
    iy = np.floor((rel @ e2 + half_m) / cell_m).astype(int)
    ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
    flat = iy[ok] * size + ix[ok]
    g = gray[sel][ok].astype(np.float64)
    cnt = np.bincount(flat, minlength=size * size).astype(np.float32).reshape(size, size)
    sm = np.bincount(flat, weights=g, minlength=size * size).astype(np.float32).reshape(size, size)
    bc = cv2.GaussianBlur(cnt, (0, 0), sigma_cells)
    bs = cv2.GaussianBlur(sm, (0, 0), sigma_cells)
    # 유효 영역은 넓은 창(3배 블러)의 점 밀도로 판정 - 점이 성글어서(셀당 0.2개 안팎) 좁은 창으로
    # 판정하면 마스크가 얼룩덜룩해져서 이후 erode에서 전부 사라짐
    cov = cv2.GaussianBlur(cnt, (0, 0), 3.0 * sigma_cells)
    valid = (cov > 0.06) & (bc > 0.05)
    img = np.where(valid, bs / np.maximum(bc, 1e-6), 0.0).astype(np.float32)
    return img, valid


def _texture_shift(imgA, validA, imgB, validB, erode_cells=13):
    """두 무늬 지도 사이의 이동량(cells): B의 무늬가 A 대비 (tx,ty)만큼 이동해 있음.
    위상상관은 마스크 경계/성근 점 노이즈 때문에 이동량을 0 쪽으로 크게 과소추정해서(합성 검증에서
    주입값의 30~40%만 복원) 쓰지 않고, 마스크를 지원하는 ECC(평행이동 모델)로 직접 최소화함.
    공통 유효영역을 erode_cells만큼 깎은 마스크 안의 픽셀만 비용에 쓰므로 경계 효과가 없음.
    반환 (tx, ty, cc) - cc는 ECC 최종 상관계수(0~1, 낮으면 신뢰 낮음). 실패 시 None."""
    m = (validA & validB).astype(np.uint8)
    if m.sum() < 800:
        return None
    m_er = cv2.erode(m, np.ones((erode_cells, erode_cells), np.uint8))
    if m_er.sum() < 400:
        return None
    mb = m.astype(bool)
    mean = float(imgA[mb].mean()), float(imgB[mb].mean())
    A = np.where(mb, imgA, mean[0]).astype(np.float32)
    B = np.where(mb, imgB, mean[1]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
    try:
        # 1단계: 1/2 해상도로 큰 이동까지 수렴, 2단계: 원해상도로 정밀화
        h2, w2 = A.shape[0] // 2, A.shape[1] // 2
        A2 = cv2.resize(A, (w2, h2), interpolation=cv2.INTER_AREA)
        B2 = cv2.resize(B, (w2, h2), interpolation=cv2.INTER_AREA)
        m2 = cv2.resize(m_er, (w2, h2), interpolation=cv2.INTER_NEAREST)
        warp = np.eye(2, 3, dtype=np.float32)
        _, warp = cv2.findTransformECC(A2, B2, warp, cv2.MOTION_TRANSLATION, crit, m2, 5)
        warp[:, 2] *= 2.0
        cc, warp = cv2.findTransformECC(A, B, warp, cv2.MOTION_TRANSLATION, crit, m_er, 5)
    except cv2.error:
        return None
    return float(warp[0, 2]), float(warp[1, 2]), float(cc)


def registration_residual_report(clouds_c0_m, colors_list, labels, log=print):
    """보정 후 시점 간 남은 어긋남 리포트.
    - 텍스처(mm): 테이블 무늬 면내 어긋남. depth 보정이 무늬 정렬을 쓰면 정렬에 쓰인 값이라 '수렴 확인'용
      (0에 가까워야 정상). 무늬 정렬을 못 쓴 시점에서는 독립 지표로 읽힘.
    - 윗면중심차(mm): 윗면 높이가 front와 일치하는 시점에 한해 윗면 점 중심의 면내 차이 - 무늬 정렬과 독립인
      '물체 수준' 일치도. 윗면 가림/림 편향으로 몇 mm 바닥값이 있음.
    - 표면거리(mm): 윗면 점끼리 최근접 거리(양방향 평균). 점 간격이 바닥값이라 1~2mm 정상.
    - 높이차(mm): 윗면 높이 불일치. 크면(수 mm 이상) 서로 다른 면을 윗면으로 잡았거나 depth 오차가 큰 것."""
    from scipy.spatial import cKDTree
    margin, radius = DEPTH_REFINE_OBJ_MARGIN_M, DEPTH_REFINE_OBJ_RADIUS_M
    band = DEPTH_REFINE_TOP_BAND_M
    pts0 = clouds_c0_m[0]
    n0, d0, _ = _oriented_plane(pts0)
    pivot = _find_object_center(pts0, n0, d0, margin, radius)
    if pivot is None:
        log("\n[정합 잔차] front에서 물체를 못 찾음 - 리포트 생략")
        return
    e1, e2 = _plane_basis(n0)
    cell = RESIDUAL_TEXTURE_CELL_M
    kw = dict(n=n0, d=d0, origin_m=pivot, e1=e1, e2=e2, half_m=RESIDUAL_TEXTURE_HALF_M,
              cell_m=cell, h_band_m=RESIDUAL_TEXTURE_H_BAND_M, sigma_cells=RESIDUAL_TEXTURE_SIGMA_CELLS)

    def gray_of(c):
        return np.asarray(c, dtype=np.float64).mean(axis=1)

    imgs = [_plane_texture_map(p, gray_of(c), **kw) for p, c in zip(clouds_c0_m, colors_list)]
    tops = [_top_face_points(p, n0, d0, pivot, margin, radius, band) for p in clouds_c0_m]

    log("\n[정합 잔차] 보정 후 남은 어긋남 (front 기준)")
    log("  텍스처=테이블 무늬 면내(수렴 확인) / 윗면중심차=물체 윗면 면내(독립) / 표면거리 / 윗면높이차")
    log(f"{'시점':<8}{'텍스처mm':>9}{'cc':>6}{'윗면중심차mm':>13}{'표면거리mm':>11}{'윗면높이차mm':>13}")
    for i in range(1, len(clouds_c0_m)):
        lab = labels[i]
        tex = cc_s = "-"
        if imgs[0][0] is not None and imgs[i][0] is not None:
            foot = _footprint_mask([pts0, clouds_c0_m[i]], n0, d0, pivot, e1, e2, RESIDUAL_TEXTURE_HALF_M,
                                   cell, margin, DEPTH_REFINE_FOOTPRINT_DILATE_M)
            r = _texture_shift(imgs[0][0], imgs[0][1] & ~foot, imgs[i][0], imgs[i][1] & ~foot)
            if r is not None:
                dx, dy, cc = r
                tex = f"{np.hypot(dx, dy)*cell*1000:.1f}"
                cc_s = f"{cc:.2f}" + ("?" if cc < 0.5 else "")
        cd = sd = hd = "-"
        if tops[0] is not None and tops[i] is not None:
            A, hA = tops[0]
            B, hB = tops[i]
            hd = f"{(hB - hA)*1000:+.1f}"
            dA = cKDTree(A).query(B)[0]
            dB = cKDTree(B).query(A)[0]
            sd = f"{0.5*(dA.mean() + dB.mean())*1000:.1f}"
            if abs(hB - hA) <= DEPTH_REFINE_MAX_TOP_DH_M:
                dc = B.mean(axis=0) - A.mean(axis=0)
                cd = f"{np.linalg.norm(dc - (dc @ n0) * n0)*1000:.1f}"
            else:
                cd = "높이불일치"
        log(f"{lab:<8}{tex:>9}{cc_s:>6}{cd:>13}{sd:>11}{hd:>13}")
    log("  (cc 뒤 '?'는 무늬 상관이 약해 신뢰 낮음 / 윗면중심차 '높이불일치'는 윗면이 서로 다른 면이라 비교 불가)")


def per_object_residual_report(clouds_c0_m, labels, infos=None, log=print):
    """물체별 정합 잔차. 기존 [물체 일관성]/[정합 잔차]의 윗면중심차는 pivot 반경 안 점을 한 물체로 보는
    단일 물체 지표라, 물체가 여럿이면 시점마다 보이는 물체/옆면 비율에 따라 중심이 흔들려 해석할 수 없음.
    여기서는 front 물체 덩어리마다 각 시점 덩어리와 1:1 매칭해서 윗면 중심 면내 차이/높이 차이를 따로 봄.
    독립성: 그 시점이 윗면 정렬(top)로 맞춰졌으면 같은 데이터로 잰 '수렴 확인'이고, 무늬 정렬(tex)/평면만
    이면 독립 지표임 - 표에 방법을 같이 표시함. 기울어진 시점의 윗면은 모서리 쪽이 덜 보여 몇 mm 편향 있음."""
    margin, band = DEPTH_REFINE_OBJ_MARGIN_M, DEPTH_REFINE_TOP_BAND_M
    pts0 = clouds_c0_m[0]
    n0, d0, _ = _oriented_plane(pts0)
    fcl = _find_clusters(pts0, n0, d0, margin)
    if not fcl:
        log("\n[물체별 정합 잔차] front에서 물체 덩어리를 못 찾음 - 생략")
        return
    h0 = pts0 @ n0 + d0
    ftops = [_top_face_from_mask(pts0, c["mask"], h0, band) for c in fcl]
    e1, e2 = _plane_basis(n0)
    log(f"\n[물체별 정합 잔차] front 물체 {len(fcl)}개, 각 시점과 1:1 매칭 (윗면 중심 면내 차 / 높이 차, mm)")
    if len(fcl) > 1:
        log("  (물체가 여럿이라 위 [물체 일관성]/[정합 잔차]의 중심·윗면중심차는 물체가 섞인 값 - 이 표를 볼 것)")
    items = [(k, c["center_uv"]) for k, (c, t) in enumerate(zip(fcl, ftops)) if t is not None]
    head = "".join(("물체#%d(점%d)" % (k, c["n"])).rjust(20) for k, c in enumerate(fcl))
    log(f"{'시점':<8}{'정렬':<7}{head}")
    for i in range(1, len(clouds_c0_m)):
        pts = clouds_c0_m[i]
        method = (infos[i] or {}).get("method") if infos else None
        hs = pts @ n0 + d0
        vcl = _find_clusters(pts, n0, d0, margin)
        match = _match_clusters_1to1(items, vcl, DEPTH_REFINE_MULTI_OBJ_MATCH_DIST_M) if vcl else {}
        cells = []
        for k, ft in enumerate(ftops):
            if ft is None:
                cells.append("front윗면없음")
                continue
            if k not in match:
                cells.append("안보임")
                continue
            vt = _top_face_from_mask(pts, vcl[match[k][0]]["mask"], hs, band)
            if vt is None:
                cells.append("윗면없음")
                continue
            dv = vt[0] - ft[0]
            dh = (vt[1] - ft[1]) * 1000.0
            dl = float(np.linalg.norm(dv - (dv @ n0) * n0)) * 1000.0
            cells.append(f"{dl:.1f} / {dh:+.1f}" + ("" if abs(dh) <= DEPTH_REFINE_MAX_TOP_DH_M * 1000 else "(높이X)"))
        mlab = {"tex": "무늬", "top": "윗면*", None: "평면만"}.get(method, str(method))
        log(f"{labels[i]:<8}{mlab:<7}" + "".join(f"{c:>20}" for c in cells))
    log("  ('윗면*'는 이 값으로 정렬한 시점이라 독립 지표 아님 / '(높이X)'는 다른 면을 윗면으로 잡은 것 - 면내 차 무의미)")


def compose_view_to_c0(T_c0_ck_mm, info):
    """시점 k 카메라 좌표(m) -> 최종(보정 후) front 좌표(m) 4x4.
    = depth 보정 B(p' = R(p - pivot) + pivot + dz*n0 + d_apply) @ 캘리브 T_c0_ck(이동 mm -> m).
    info가 없거나 보정이 적용되지 않은 시점(R 없음)은 B = I."""
    A = np.eye(4)
    T = np.asarray(T_c0_ck_mm, dtype=np.float64)
    A[:3, :3] = T[:3, :3]
    A[:3, 3] = T[:3, 3] / 1000.0
    B = np.eye(4)
    if info and info.get("R") is not None:
        R = np.asarray(info["R"], dtype=np.float64)
        pivot = np.asarray(info["pivot"], dtype=np.float64)
        n0 = np.asarray(info["n0"], dtype=np.float64)
        B[:3, :3] = R
        B[:3, 3] = pivot - R @ pivot + float(info["dz_m"]) * n0 + np.asarray(info["d_apply"], dtype=np.float64)
    return B @ A


def carve_free_space(clouds_c0_m, depth_list, K_list, M_list, depth_tol_m=None, lateral_tol_m=None,
                     min_votes=None):
    """자유공간 카빙. clouds_c0_m[i]: 시점 i 점(최종 front 좌표, m). depth_list[j]: 시점 j depth(m, 무효=0,
    엣지필터로 뺀 픽셀도 0으로 넣을 것 - 불확실한 픽셀은 근거로 안 씀). K_list[j]: dict fx,fy,cx,cy.
    M_list[j]: 시점 j 카메라 -> front 4x4(compose_view_to_c0). depth가 None인 시점은 판정에 안 씀.
    점 p(시점 i)를 시점 j(!= i)로 투영해서, 투영 픽셀 주변(lateral_tol_m 반경에 해당하는 창) 유효 depth의
    최솟값(= 그 근처에서 j가 본 가장 가까운 표면)이 p보다 depth_tol_m 넘게 멀면 'j가 p를 관통해서 봤다'로
    한 표. 표가 min_votes 이상이면 제거.
    반환 (keep 마스크 리스트, votes[i][j] 제거 기여 행렬(첫 관통 시점 기준이 아니라 표 수))."""
    depth_tol_m = CARVE_DEPTH_TOL_M if depth_tol_m is None else depth_tol_m
    lateral_tol_m = CARVE_LATERAL_TOL_M if lateral_tol_m is None else lateral_tol_m
    min_votes = CARVE_MIN_VOTES if min_votes is None else min_votes
    nv = len(clouds_c0_m)
    votes = [np.zeros(len(c), dtype=np.int32) for c in clouds_c0_m]
    contrib = np.zeros((nv, nv), dtype=np.int64)
    BIG = 1.0e3
    for j in range(nv):
        D = depth_list[j]
        if D is None:
            continue
        D = np.asarray(D, dtype=np.float32)
        valid = D > 0
        if not valid.any():
            continue
        K = K_list[j]
        z_ref = float(np.median(D[valid]))
        r = int(np.ceil(K["fx"] * lateral_tol_m / max(z_ref, 1e-3)))
        Dm = np.where(valid, D, BIG).astype(np.float32)
        if r > 0:
            Dm = cv2.erode(Dm, np.ones((2 * r + 1, 2 * r + 1), np.uint8))
        Minv = np.linalg.inv(np.asarray(M_list[j], dtype=np.float64))
        H, W = D.shape
        for i in range(nv):
            if i == j or len(clouds_c0_m[i]) == 0:
                continue
            q = clouds_c0_m[i] @ Minv[:3, :3].T + Minv[:3, 3]
            z = q[:, 2]
            front = z > 0.05
            u = np.full(len(q), -1, dtype=np.int64)
            v = np.full(len(q), -1, dtype=np.int64)
            u[front] = np.round(K["fx"] * q[front, 0] / z[front] + K["cx"]).astype(np.int64)
            v[front] = np.round(K["fy"] * q[front, 1] / z[front] + K["cy"]).astype(np.int64)
            inb = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            idx = np.where(inb)[0]
            dmin = Dm[v[idx], u[idx]]
            hit = (dmin < BIG * 0.5) & (dmin > z[idx] + depth_tol_m)
            votes[i][idx[hit]] += 1
            contrib[i, j] += int(hit.sum())
    keep = [vt < min_votes for vt in votes]
    return keep, contrib


def assign_points_to_objects(cloud_pts_m, query_pts_m, max_dist_m=None, margin_m=None):
    """점군에서 테이블 위 물체 덩어리를 찾고(_find_clusters), query 점마다 가장 가까운 덩어리 번호를 줌
    (가장 가까운 덩어리 점까지 max_dist_m 넘으면 -1). 반환 (번호 배열, 덩어리 수)."""
    from scipy.spatial import cKDTree
    max_dist_m = GRASP_OBJECT_ASSIGN_DIST_M if max_dist_m is None else max_dist_m
    margin_m = DEPTH_REFINE_OBJ_MARGIN_M if margin_m is None else margin_m
    q = np.asarray(query_pts_m, dtype=np.float64).reshape(-1, 3)
    ids = np.full(len(q), -1, dtype=np.int64)
    try:
        n, d, _ = _oriented_plane(cloud_pts_m)
    except Exception:
        return ids, 0
    cl = _find_clusters(cloud_pts_m, n, d, margin_m)
    if not cl or len(q) == 0:
        return ids, len(cl)
    best = np.full(len(q), np.inf)
    for k, c in enumerate(cl):
        dist, _ = cKDTree(cloud_pts_m[c["mask"]]).query(q)
        better = (dist < best) & (dist <= max_dist_m)
        ids[better] = k
        best = np.where(better, dist, best)
    return ids, len(cl)


def pick_candidates_per_object(cands, max_total, per_object):
    """cands: score 내림차순 dict 리스트('obj' 키, -1 = 소속 없음). 물체별로 먼저 per_object개씩
    (물체 순서는 그 물체 최고 score 순) 보장하고 남는 자리는 score 순으로 채움. 결과는 score 내림차순."""
    chosen, count = [], {}
    for c in cands:
        if len(chosen) >= max_total:
            break
        o = c.get("obj", -1)
        if o >= 0 and count.get(o, 0) < per_object:
            chosen.append(c)
            count[o] = count.get(o, 0) + 1
    for c in cands:
        if len(chosen) >= max_total:
            break
        if not any(c is x for x in chosen):
            chosen.append(c)
    chosen.sort(key=lambda c: -c["score"])
    return chosen


def _gripper_boxes_local():
    """TCP 좌표계(mm) 박스 리스트: (이름, 중심(3,), 반치수(3,), 종류 'finger'|'body')."""
    fb = GRIPPER_FINGER_BOX
    half_open = GRIPPER_PHYSICAL_OPENING_MM / 2.0
    xc = half_open + fb["thickness_mm"] / 2.0
    boxes = []
    for sgn, nm in ((1.0, "finger+"), (-1.0, "finger-")):
        boxes.append((nm, np.array([sgn * xc, 0.0, -fb["length_mm"] / 2.0]),
                      np.array([fb["thickness_mm"] / 2.0, fb["half_depth_mm"], fb["length_mm"] / 2.0]), "finger"))
    for nm, c, h in GRIPPER_BODY_BOXES:
        boxes.append((nm, np.asarray(c, dtype=float), np.asarray(h, dtype=float), "body"))
    return boxes


def gripper_clearance(R_base, tcp_base_mm, cloud_base_mm=None, table_plane=None, sweep_dir=None,
                      sweep_mm=0.0, step_mm=None):
    """그리퍼 손가락/몸체/카메라 박스를 최종 TCP 자세(R_base 열 = 로봇 TCP X,Y,Z, Z = 접근 방향)에 놓고
    sweep_dir(단위벡터, 베이스) 방향으로 0~sweep_mm까지 쓸면서 간섭 검사.
      - table_plane=(n(3,), d_mm): 높이 h = n.p + d (mm, 위가 +). 몸체 박스 꼭짓점은 h >=
        GRIPPER_TABLE_CLEARANCE_MM. 손가락 꼭짓점은 테이블면 아래로 못 가되, TCP 자체가 기존 Z 하한
        클리핑으로 테이블면보다 낮으면 그 높이까지는 허용(수직 파지는 예전과 동일, 기울면 손가락 모서리가
        TCP보다 내려가는 만큼 걸러짐). 평면 추정 차이 1mm 여유.
      - cloud_base_mm: 박스 안 점이 GRIPPER_CLOUD_MIN_POINTS 이상이면 간섭. 손가락은 테이블 높이
        GRIPPER_FINGER_IGNORE_BELOW_MM 이하 점은 무시(테이블은 평면 검사가 담당). 두 손가락 사이 공간
        (물체가 들어갈 자리)은 박스에 포함 안 됨.
    반환 (통과 여부, 사유 문자열 또는 None)."""
    step_mm = GRIPPER_SWEEP_STEP_MM if step_mm is None else step_mm
    R = np.asarray(R_base, dtype=np.float64)
    tcp = np.asarray(tcp_base_mm, dtype=np.float64)
    offs = [0.0]
    if sweep_dir is not None and sweep_mm > 0:
        offs = list(np.arange(0.0, sweep_mm + 1e-6, step_mm))
    sd = np.zeros(3) if sweep_dir is None else np.asarray(sweep_dir, dtype=np.float64)
    corners_unit = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
    boxes = _gripper_boxes_local()

    if table_plane is not None:
        n, d = np.asarray(table_plane[0], dtype=np.float64), float(table_plane[1])
        finger_lim = min(float(tcp @ n + d), 0.0) - 1.0
        for nm, c, h, kind in boxes:
            pts = (c + corners_unit * h) @ R.T + tcp    # 스윕은 위로(또는 뒤로)만 가므로 최종 자세가 최저
            hmin = float((pts @ n + d).min())
            lim = GRIPPER_TABLE_CLEARANCE_MM if kind == "body" else finger_lim
            if hmin < lim - 1e-6:
                return False, f"{nm}이(가) 테이블 평면 {hmin:.0f}mm(허용 {lim:.0f}mm 이상)"

    if cloud_base_mm is not None and len(cloud_base_mm) > 0:
        P = np.asarray(cloud_base_mm, dtype=np.float64)
        reach = float(max(np.linalg.norm(np.abs(c) + h) for _, c, h, _ in boxes)) + (max(offs) if offs else 0.0)
        near = P[np.linalg.norm(P - tcp, axis=1) <= reach + 5.0]
        if len(near) == 0:
            return True, None
        hts = (near @ np.asarray(table_plane[0]) + float(table_plane[1])) if table_plane is not None else None
        for o in offs:
            local = (near - (tcp + o * sd)) @ R          # 베이스 -> TCP 좌표계
            for nm, c, h, kind in boxes:
                inside = np.all(np.abs(local - c) <= h, axis=1)
                if kind == "finger" and hts is not None:
                    inside &= hts > GRIPPER_FINGER_IGNORE_BELOW_MM
                cnt = int(inside.sum())
                if cnt >= GRIPPER_CLOUD_MIN_POINTS:
                    where = "최종 자세" if o == 0 else f"접근 경로 +{o:.0f}mm"
                    return False, f"{nm}이(가) 점군 {cnt}점과 간섭({where})"
    return True, None


def approach_tilt_deg(R_base):
    """로봇 TCP 접근축(R_base 3번째 열)과 월드 -Z(수직 하강) 사이 각도(도). 0 = 수직, 90 = 수평."""
    a = np.asarray(R_base, dtype=np.float64)[:, 2]
    return float(np.degrees(np.arccos(np.clip(-a[2] / max(np.linalg.norm(a), 1e-12), -1.0, 1.0))))


def camera_range_report(T_c0_ck_list, pts0_m, labels, zmin_mm_list=None, log=print):
    """시점별 카메라에서 본 물체의 예상 depth(광축 방향 거리)를 계산해 RealSense 최소 측정거리(Min-Z)와 비교.
    카메라에 가까운 키 큰 물체의 윗부분이 최소 거리 안쪽이라 depth가 무효가 되는지(=특정 높이 이상이
    통째로 사라지는지)를 F키 로그에서 바로 확인하기 위한 리포트. T_c0_ck는 mm 단위 4x4(front는 단위행렬).
    잘림 높이는 물체 밑면~윗면 사이 depth가 선형으로 변한다고 보고 계산한 추정값."""
    margin, radius = DEPTH_REFINE_OBJ_MARGIN_M, DEPTH_REFINE_OBJ_RADIUS_M
    n0, d0, _ = _oriented_plane(pts0_m)
    pivot = _find_object_center(pts0_m, n0, d0, margin, radius)
    if pivot is None:
        log("\n[촬영거리] front에서 물체를 못 찾음 - 리포트 생략")
        return
    top = _top_face_points(pts0_m, n0, d0, pivot, margin, radius, DEPTH_REFINE_TOP_BAND_M)
    if top is None:
        log("\n[촬영거리] front에서 물체 윗면을 못 찾음 - 리포트 생략")
        return
    c_top = top[0].mean(axis=0)
    h_top = top[1]
    base = pivot - float(pivot @ n0 + d0) * n0          # 물체 아래 테이블 위의 점
    ref = " / ".join(f"{name}={mz:.0f}mm" for name, mz in RS_MIN_Z_MM)
    log(f"\n[촬영거리] 카메라 광축(depth) 방향 거리 - RealSense D435 최소 측정거리(Min-Z): {ref}")
    log(f"  front 기준 물체 높이(윗면) {h_top*1000:.0f}mm. 밑면=테이블. 이보다 카메라에 가까운 부분은 depth 무효")
    head = f"{'시점':<8}{'밑면depth':>10}{'윗면depth':>10}"
    for name, _mz in RS_MIN_Z_MM:
        head += f"{name + ' 기준':>24}"
    head += f"{'측정된 최소z':>13}"
    log(head)
    for i, (T, lab) in enumerate(zip(T_c0_ck_list, labels)):
        Tm = np.asarray(T, dtype=float)
        ax = Tm[:3, 2]
        t = Tm[:3, 3] / 1000.0
        z_base = float(ax @ (base - t)) * 1000.0
        z_top = float(ax @ (c_top - t)) * 1000.0
        cells = ""
        for _name, mz in RS_MIN_Z_MM:
            if z_top >= mz:
                txt = f"윗면까지 유효(+{z_top - mz:.0f}mm)"
            elif z_base <= mz:
                txt = "물체 전체 무효"
            else:
                txt = f"{h_top * 1000.0 * (z_base - mz) / (z_base - z_top):.0f}mm 이상 무효"
            cells += f"{txt:>24}"
        zm = ("-" if (zmin_mm_list is None or zmin_mm_list[i] is None) else f"{zmin_mm_list[i]:.0f}mm")
        log(f"{lab:<8}{z_base:>8.0f}mm{z_top:>8.0f}mm{cells}{zm:>13}")
    log("  ('측정된 최소z'가 위 Min-Z 근처에서 더 안 내려가면 그 거리 안쪽이 무효라는 뜻 - 어느 해상도인지 알 수 있음)")


class NpyHandEye:
    """T_cam2gripper(4x4, 이동 mm)를 .npy에서 읽어 CameraBaseTransform을 대체.
    T_base_camera = T_base_gripper(zyx Euler) @ X. 노드가 쓰는 두 메서드만 구현."""

    def __init__(self, path):
        X = np.load(path).astype(float)
        if X.shape != (4, 4):
            raise ValueError(f"4x4 행렬이어야 함: {X.shape}")
        self.X = X

    def get_T_base_camera(self, robot_pose):
        x, y, z, rz, ry, rx = [float(v) for v in robot_pose[:6]]
        T = np.eye(4)
        T[:3, :3] = zyx_deg_to_rotation_matrix(rz, ry, rx)
        T[:3, 3] = [x, y, z]
        return T @ self.X

    def camera_point_to_base(self, point_cam_mm, robot_pose):
        T = self.get_T_base_camera(robot_pose)
        return (T @ np.array([point_cam_mm[0], point_cam_mm[1], point_cam_mm[2], 1.0]))[:3]
# ==== DIAG HELPERS END ====


class GraspNetLiveNode(Node):
    def __init__(self):
        super().__init__('graspnet_live_node')
        self.bridge = CvBridge()
        self.color_image = None
        self.depth_image = None
        self._depth_frame_count = 0   # depth 콜백이 불릴 때마다 +1 (새 프레임 수집 판별용)
        self.intrinsics = None
        self.width = None
        self.height = None

        # --- P0/P1: 실험 로깅 (2026-10-05) ---
        # 새 알고리즘 아님 - 기존 파이프라인이 이미 계산하는 값을 파일로 남기기만 함.
        # object_id/scene_id는 자동 인식 안 함(XYZ-IBD 라벨은 사람만 앎) - O키로 입력,
        # 입력 전까지는 빈 문자열로 기록됨(어떤 값도 지어내지 않음).
        self.logger = ExperimentLogger()
        self.get_logger().info(f"[실험 로거] experiment_id={self.logger.experiment_id} "
                               f"-> {self.logger.exp_dir}")
        self.scene_object_id = ""
        self.scene_id = ""

        # QoS: RealSense 기본 BEST_EFFORT publisher와 매칭 필요
        # (이전에 이 매칭 안 맞아서 구독 콜백 자체가 안 온 문제가 있었음 - 재발 방지)
        self.create_subscription(Image, '/camera/camera/color/image_raw',
                                  self.color_cb, qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw',
                                  self.depth_cb, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/camera/camera/color/camera_info',
                                  self.info_cb, qos_profile_sensor_data)

        self.pkl_intrinsics = None
        if CLOUD_USE_PKL_INTRINSICS and ARUCO_AVAILABLE:
            try:
                _K, _ = load_camera_intrinsics(CALIBRATION_FILE)
                self.pkl_intrinsics = {"fx": float(_K[0][0]), "fy": float(_K[1][1]),
                                       "cx": float(_K[0][2]), "cy": float(_K[1][2])}
            except Exception as e:
                self.get_logger().warn(f"PKL intrinsics 로드 실패({e}) - 클라우드는 ROS 값 사용.")

        self.get_logger().info("GraspNet 모델 로드 중...")
        self.net, self.device = get_net(CHECKPOINT_PATH)

        # --- 로봇 좌표변환 연결 (실패해도 노드는 계속 동작, 좌표변환만 건너뜀) ---
        self.cam_base = None
        self.robot = None
        if not ROBOT_MODULES_AVAILABLE:
            self.get_logger().warn(
                f"camera_base_transform/zeus_client import 실패({_robot_import_error}) - "
                "좌표변환 없이 시각화만 진행함.")
        else:
            try:
                self.cam_base = CameraBaseTransform(HANDEYE_JSON)
            except Exception as e:
                self.get_logger().warn(f"handeye 결과 로드 실패({e}) - 좌표변환 비활성화.")
            try:
                self.robot = ZeusRobotClient()
                self.get_logger().info(
                    "로봇 서버 연결됨 - top grasp 확인 후 실제 Pick & Place 실행 가능. "
                    "Tool1(TCP) 활성 상태인지 반드시 확인할 것.")
            except Exception as e:
                self.get_logger().warn(
                    f"로봇 서버 연결 실패({e}) - 좌표변환 비활성화, 시각화만 진행함.")
                self.robot = None

        if HANDEYE_OVERRIDE_NPY:
            try:
                self.cam_base = NpyHandEye(HANDEYE_OVERRIDE_NPY)
                self.get_logger().info(f"핸드아이 오버라이드 적용: {HANDEYE_OVERRIDE_NPY}")
            except Exception as e:
                self.get_logger().warn(f"핸드아이 오버라이드 로드 실패({e}) - 기존 JSON 결과 사용.")

        self.fixed_view_joints = {}
        if os.path.exists(FIXED_VIEW_JOINTS_JSON):
            try:
                with open(FIXED_VIEW_JOINTS_JSON) as f:
                    self.fixed_view_joints = json.load(f)
                self.get_logger().info(
                    f"고정 웨이포인트 로드: {list(self.fixed_view_joints.keys())} "
                    f"({FIXED_VIEW_JOINTS_JSON})")
            except Exception as e:
                self.get_logger().warn(f"고정 웨이포인트 로드 실패({e}) - 빈 상태로 시작.")
        self.fixed_view_transforms = {}
        if os.path.exists(FIXED_VIEW_TRANSFORMS_JSON):
            try:
                with open(FIXED_VIEW_TRANSFORMS_JSON) as f:
                    self.fixed_view_transforms = json.load(f).get("T_c0_ck", {})
                self.get_logger().info(
                    f"고정시점 상대변환(T_c0_ck) 로드: {list(self.fixed_view_transforms.keys())}")
            except Exception as e:
                self.get_logger().warn(f"고정시점 상대변환 로드 실패({e}) - 런타임 핸드아이 폴백 사용.")
        self._warned_fixed_transform_fallback = False

        cv2.namedWindow("live view (SPACE=capture, M=multiview, D=diagnose, "
                        "W=fixed-view waypoint, F=fixed-view multiview, ESC=quit)")
        self.get_logger().info(
            "준비 완료. SPACE=캡처/추론, M=다중시점(물체추적), D=재현성진단, "
            "W=고정 웨이포인트 저장, F=다중시점(고정시점), ESC=종료.")

    def color_cb(self, msg):
        self.color_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def depth_cb(self, msg):
        self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='16UC1')
        self._depth_frame_count += 1

    def info_cb(self, msg):
        self.intrinsics = {"fx": msg.k[0], "fy": msg.k[4], "cx": msg.k[2], "cy": msg.k[5]}
        self.width = msg.width
        self.height = msg.height

    def _cloud_intrinsics(self):
        """포인트클라우드 생성용 intrinsics. CLOUD_USE_PKL_INTRINSICS가 True이고 PKL 값이 현재
        해상도와 맞아 보일 때만 PKL, 아니면 ROS(camera_info) 값."""
        k = self.pkl_intrinsics
        if k is not None and self.width and self.height:
            if abs(k["cx"] - self.width / 2) < 0.1 * self.width and abs(k["cy"] - self.height / 2) < 0.1 * self.height:
                return k
            if not getattr(self, "_warned_pkl", False):
                self.get_logger().warn("PKL intrinsics가 현재 해상도와 안 맞아 보임 - ROS 값 사용.")
                self._warned_pkl = True
        return self.intrinsics

    def _append_refine_log(self, labels, infos):
        """시점별 depth 보정 변환을 ZEUS_DIR/f_debug/refine_log.jsonl에 한 줄씩 추가.
        bake_refine_into_transforms.py가 이걸 모아 실행마다 일정한(계통) 보정량을 T_c0_ck에 굽는 데 씀."""
        import time as _time
        path = os.path.join(ZEUS_DIR, "f_debug", "refine_log.jsonl")
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            n_w = 0
            with open(path, "a") as f:
                for lab, info in zip(labels, infos):
                    if not info or info.get("R") is None:
                        continue
                    rec = {"ts": _time.strftime("%Y-%m-%d %H:%M:%S"), "view": lab}
                    for k in ("method", "cc", "R", "pivot", "pivot_table", "n0", "dz_m", "d_apply",
                              "tilt_deg", "lateral_mm"):
                        rec[k] = info.get(k)
                    f.write(json.dumps(rec) + "\n")
                    n_w += 1
            self.get_logger().info(f"[보정 로그] {n_w}개 시점 기록 -> {path}")
        except Exception as e:
            self.get_logger().warn(f"보정 로그 저장 실패({e})")

    def _make_debug_dir(self):
        """F키 실행 1회분 디버그 점군 저장 폴더 (FIXED_VIEW_DEBUG_SAVE=False면 None)."""
        if not FIXED_VIEW_DEBUG_SAVE:
            return None
        import time as _time
        d = os.path.join(ZEUS_DIR, "f_debug", _time.strftime("%Y%m%d_%H%M%S"))
        try:
            os.makedirs(d, exist_ok=True)
        except Exception as e:
            self.get_logger().warn(f"디버그 폴더 생성 실패({e}) - 점군 저장 생략")
            return None
        return d

    def _save_debug_clouds(self, dbg_dir, clouds_m, colors, labels, tag, per_view=False):
        """시점별 점군을 PLY로 저장. <tag>_viewcolored.ply는 시점마다 다른 색(front 회색, az0 빨강,
        az90 초록, az180 파랑, az270 주황)으로 합친 것 - 어느 시점이 떠 있는 점/일그러짐을 만드는지
        Open3D(예: open3d.visualization.draw_geometries)로 열어서 색으로 바로 확인할 수 있음.
        per_view=True면 시점별 원본 색 PLY도 저장."""
        if dbg_dir is None:
            return
        palette = [(0.6, 0.6, 0.6), (0.9, 0.2, 0.2), (0.2, 0.7, 0.2), (0.2, 0.3, 0.9), (0.95, 0.6, 0.1)]
        try:
            allp, allc = [], []
            for i, (p, c, lab) in enumerate(zip(clouds_m, colors, labels)):
                allp.append(p)
                allc.append(np.tile(palette[i % len(palette)], (len(p), 1)))
                if per_view:
                    pcd_v = o3d.geometry.PointCloud()
                    pcd_v.points = o3d.utility.Vector3dVector(np.asarray(p, dtype=np.float64))
                    pcd_v.colors = o3d.utility.Vector3dVector(np.asarray(c, dtype=np.float64))
                    o3d.io.write_point_cloud(os.path.join(dbg_dir, f"{tag}_view_{lab}.ply"), pcd_v)
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(np.concatenate(allp, axis=0).astype(np.float64))
            pcd.colors = o3d.utility.Vector3dVector(np.concatenate(allc, axis=0).astype(np.float64))
            o3d.io.write_point_cloud(os.path.join(dbg_dir, f"{tag}_viewcolored.ply"), pcd)
        except Exception as e:
            self.get_logger().warn(f"디버그 점군 저장 실패({e})")

    def _collect_median_depth(self, n_frames=None, timeout_s=None):
        """로봇이 정지한 상태에서 들어오는 새 depth 프레임을 n_frames장 모아 픽셀별 중앙값 depth를 반환.
        충분히 못 모으면(DEPTH_MEDIAN_MIN_FRAMES 미만) None -> 호출부가 최신 한 장으로 대체."""
        import time as _time
        n_frames = DEPTH_MEDIAN_FRAMES if n_frames is None else n_frames
        timeout_s = DEPTH_MEDIAN_TIMEOUT_S if timeout_s is None else timeout_s
        if n_frames <= 1:
            return None
        frames = []
        last = self._depth_frame_count
        t0 = _time.time()
        t_end = t0 + timeout_s
        while len(frames) < n_frames and _time.time() < t_end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if self._depth_frame_count != last and self.depth_image is not None:
                last = self._depth_frame_count
                frames.append(self.depth_image.copy())
        if len(frames) < DEPTH_MEDIAN_MIN_FRAMES:
            self.get_logger().warn(
                f"[다중프레임] depth {len(frames)}장만 수집됨(최소 {DEPTH_MEDIAN_MIN_FRAMES}) - 최신 한 장 사용")
            return None
        med = median_depth_stack(frames, DEPTH_MEDIAN_MIN_VALID_RATIO)
        self.get_logger().info(
            f"[다중프레임] depth {len(frames)}장 중앙값 사용 (수집 {_time.time() - t0:.1f}초)")
        return med

    def _capture_and_mask_median(self):
        """depth 여러 장 중앙값으로 _capture_and_mask_current_frame 실행 (실패 시 최신 한 장으로 대체)."""
        return self._capture_and_mask_current_frame(depth_override=self._collect_median_depth())

    def _capture_and_mask_current_frame(self, depth_override=None):
        """현재 self.color_image/self.depth_image(또는 depth_override)로 마스킹된 point cloud 생성.
        반환: (cloud_masked_m(Nx3, camera frame), color_masked(Nx3),
               table_centroid_cam_mm, object_centroid_cam_mm) 실패 시 전부 None."""
        color = cv2.cvtColor(self.color_image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        depth_src = self.depth_image if depth_override is None else depth_override
        depth = depth_src.astype(np.float32)  # RealSense: mm 단위, 16UC1

        _ki = self._cloud_intrinsics()
        camera = GraspNetCameraInfo(
            float(self.width), float(self.height),
            _ki["fx"], _ki["fy"], _ki["cx"], _ki["cy"],
            1000.0
        )
        cloud = create_point_cloud_from_depth_image(depth, camera, organized=True)

        valid_mask = depth > 0

        depth_mm = depth
        if EDGE_FILTER_IGNORE_INVALID:
            grad_mag = depth_gradient_valid_only(depth_mm, valid_mask)
        else:
            grad_x = cv2.Sobel(depth_mm, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(depth_mm, cv2.CV_32F, 0, 1, ksize=3)
            grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2) / 8.0
        edge_mask = grad_mag > EDGE_GRADIENT_THRESHOLD_MM_PER_PX
        try:
            st = edge_filter_loss_stats(depth_mm, valid_mask, EDGE_GRADIENT_THRESHOLD_MM_PER_PX)
            if st is not None:
                sp = ""
                if st["sparse"] > 0:
                    sp = (f" | depth 성근 영역({st['sparse']}px)만: {st['sparse_old_pct']:.0f}% -> "
                          f"{st['sparse_new_pct']:.0f}%")
                self.get_logger().info(
                    f"[엣지필터] 유효 depth {st['valid']}px 중 제거: 예전방식 {st['old_pct']:.1f}% -> "
                    f"무효이웃무시 {st['new_pct']:.1f}%{sp}  (적용: "
                    f"{'무효이웃무시' if EDGE_FILTER_IGNORE_INVALID else '예전방식'})")
        except Exception as e:
            self.get_logger().warn(f"엣지필터 손실 진단 실패({e})")
        valid_mask = valid_mask & (~edge_mask)
        # 자유공간 카빙 근거용: 이번 캡처에 실제로 쓴 depth(m, 엣지필터로 뺀 불확실 픽셀 = 0)와 intrinsics
        self._last_capture_depth_m = np.where(valid_mask, depth / 1000.0, 0.0).astype(np.float32)
        self._last_capture_K = dict(_ki)

        cloud_valid = cloud[valid_mask]
        color_valid = color[valid_mask]

        pcd_full = o3d.geometry.PointCloud()
        pcd_full.points = o3d.utility.Vector3dVector(cloud_valid.astype(np.float64))
        pcd_full.colors = o3d.utility.Vector3dVector(color_valid.astype(np.float64))
        pcd_full = pcd_full.voxel_down_sample(voxel_size=VOXEL_DOWNSAMPLE_M)

        if len(pcd_full.points) < 100:
            self.get_logger().warn("다운샘플 후 포인트가 너무 적습니다 - 이 프레임 스킵")
            return None, None, None, None

        all_points = np.asarray(pcd_full.points)
        all_colors = np.asarray(pcd_full.colors)
        table_centroid_cam_mm = None
        object_centroid_cam_mm = None

        try:
            _, inliers = pcd_full.segment_plane(
                distance_threshold=PLANE_DIST_THRESHOLD_M, ransac_n=3, num_iterations=1000)
            table_pts = all_points[inliers]
            xy_min = table_pts[:, :2].min(axis=0) - WORKSPACE_MARGIN_M
            xy_max = table_pts[:, :2].max(axis=0) + WORKSPACE_MARGIN_M
            z_table_mean = float(table_pts[:, 2].mean())
            z_upper_bound = z_table_mean + DROPOFF_Z_MARGIN_M
            table_centroid_cam_mm = tuple(table_pts.mean(axis=0) * 1000.0)
            self.get_logger().info(
                f"[테이블 검출] inlier {len(inliers)}/{len(all_points)} "
                f"({len(inliers)/len(all_points)*100:.1f}%), "
                f"footprint X:[{xy_min[0]:.3f},{xy_max[0]:.3f}] Y:[{xy_min[1]:.3f},{xy_max[1]:.3f}], "
                f"Z<={z_upper_bound:.3f}(테이블평균 {z_table_mean:.3f})")
            in_bounds = ((all_points[:, 0] >= xy_min[0]) & (all_points[:, 0] <= xy_max[0]) &
                         (all_points[:, 1] >= xy_min[1]) & (all_points[:, 1] <= xy_max[1]) &
                         (all_points[:, 2] <= z_upper_bound))

            # 물체 중심 근사: 테이블 평면보다 카메라 쪽으로(더 낮은 Z) 확실히
            # 튀어나온 점들의 평균 - 다중시점 궤도 계산의 중심점으로 사용.
            object_only = all_points[in_bounds & (all_points[:, 2] < z_table_mean - 0.01)]
            if len(object_only) > 0:
                object_centroid_cam_mm = tuple(object_only.mean(axis=0) * 1000.0)
        except Exception as e:
            self.get_logger().warn(f"평면 검출 실패({e}) - 전체 점 사용")
            in_bounds = np.ones(len(all_points), dtype=bool)

        cloud_masked = all_points[in_bounds]
        color_masked = all_colors[in_bounds]

        if object_centroid_cam_mm is None and len(cloud_masked) > 0:
            object_centroid_cam_mm = tuple(cloud_masked.mean(axis=0) * 1000.0)

        if len(cloud_masked) < MIN_OBJECT_POINTS:
            self.get_logger().warn(
                "테이블 영역 제한 후 포인트가 너무 적습니다 (%d개, 최소 %d개) - 이 프레임 스킵"
                % (len(cloud_masked), MIN_OBJECT_POINTS))
            return None, None, None, None

        return cloud_masked, color_masked, table_centroid_cam_mm, object_centroid_cam_mm

    def _finalize_end_points(self, cloud_masked, color_masked):
        """마스킹된 point cloud(camera frame, m)로 GraspNet 입력(end_points, cloud) 생성."""
        if len(cloud_masked) >= NUM_POINT:
            idxs = np.random.choice(len(cloud_masked), NUM_POINT, replace=False)
        else:
            idxs1 = np.arange(len(cloud_masked))
            idxs2 = np.random.choice(len(cloud_masked), NUM_POINT - len(cloud_masked), replace=True)
            idxs = np.concatenate([idxs1, idxs2], axis=0)
        cloud_sampled = cloud_masked[idxs]

        cloud_o3d = o3d.geometry.PointCloud()
        cloud_o3d.points = o3d.utility.Vector3dVector(cloud_masked.astype(np.float32))
        cloud_o3d.colors = o3d.utility.Vector3dVector(color_masked.astype(np.float32))

        end_points = dict()
        cloud_sampled_t = torch.from_numpy(
            cloud_sampled[np.newaxis].astype(np.float32)).to(self.device)
        end_points['point_clouds'] = cloud_sampled_t
        end_points['cloud_colors'] = color_masked

        return end_points, cloud_o3d

    def _get_T_gripper_camera(self, robot_pose):
        """T_base_camera(robot_pose) = T_base_gripper(robot_pose) @ T_gripper_camera 관계에서
        고정 변환 T_gripper_camera를 역산 (camera_base_transform.py를 안 건드리고
        이 노드 안에서만 계산). robot_pose: [x,y,z,rz,ry,rx] (mm, deg)."""
        T_base_camera = self.cam_base.get_T_base_camera(robot_pose)
        x, y, z, rz, ry, rx = robot_pose
        T_base_gripper = np.eye(4)
        T_base_gripper[:3, :3] = zyx_deg_to_rotation_matrix(rz, ry, rx)
        T_base_gripper[:3, 3] = [x, y, z]
        return np.linalg.inv(T_base_gripper) @ T_base_camera

    def capture_multiview_and_run_inference(self):
        """물체 주위 45도 궤도 4개 지점 + 현재(정면) 지점, 총 5개 시점의 point
        cloud를 Hand-Eye 변환만으로(ICP 없이) 베이스 좌표계에서 정합해서
        GraspNet에 넣음. 로봇을 여러 번 움직이므로 각 지점 이동 전 CHECKIK으로
        도달 가능 여부를 먼저 확인하고, 불가능하면 그 지점은 건너뜀."""
        if self.cam_base is None or self.robot is None:
            self.get_logger().warn("로봇/캘리브레이션 연결 없음 - 다중시점 캡처 불가.")
            return

        # --- 1) 현재(정면) 시점 캡처 ---
        pose0 = self.robot.get_pose()
        robot_pose0 = pose0["cartesian"]
        cloud0, color0, table_cam_mm0, object_cam_mm0 = self._capture_and_mask_current_frame()
        if cloud0 is None:
            self.get_logger().warn("정면 시점 캡처 실패 - 다중시점 캡처 중단.")
            return
        if object_cam_mm0 is None:
            self.get_logger().warn("물체 중심을 못 찾음 - 다중시점 캡처 중단.")
            return

        T_bc0 = self.cam_base.get_T_base_camera(robot_pose0)
        object_base_mm = (T_bc0[:3, :3] @ np.array(object_cam_mm0)) + T_bc0[:3, 3]
        self.get_logger().info(f"[다중시점] 물체 중심(베이스, mm) 추정: {np.round(object_base_mm, 1)}")

        # ArUco 하이브리드 변환 로직 초기화
        if ARUCO_AVAILABLE:
            cam_mat, dist_coeffs = load_camera_intrinsics(CALIBRATION_FILE)
            obj_pts_by_id = build_marker_object_points()
            aruco_dict = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
            aruco_params = cv2.aruco.DetectorParameters()
            aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

        def to_base_hybrid(points_cam_m, robot_pose, color_img):
            """ArUco 마커가 보이면 비전 기반 정밀 변환, 안 보이면 Hand-Eye 변환 적용"""
            if ARUCO_AVAILABLE and USE_MARKER_FOR_MERGE and color_img is not None:
                gray = cv2.cvtColor(color_img, cv2.COLOR_BGR2GRAY)
                ok, cam_pos_ws, R_ws_cam, _, _ = estimate_camera_pose(
                    gray, aruco_detector, cam_mat, dist_coeffs, obj_pts_by_id)
                if ok:
                    pts_mm = points_cam_m * 1000.0
                    pts_base_mm = (R_ws_cam @ pts_mm.T).T + cam_pos_ws
                    return pts_base_mm / 1000.0
                else:
                    self.get_logger().warn("[다중시점] 마커 미검출: Hand-Eye 역산으로 폴백(오차 발생 가능)")

            # Fallback: 로봇 기구학(Hand-Eye) 사용
            T_bc = self.cam_base.get_T_base_camera(robot_pose)
            pts_mm = points_cam_m * 1000.0
            pts_base_mm = (T_bc[:3, :3] @ pts_mm.T).T + T_bc[:3, 3]
            return pts_base_mm / 1000.0

        merged_base_points = [to_base_hybrid(cloud0, robot_pose0, self.color_image)]
        merged_colors = [color0]
        view_labels = ["front"]

        T_gripper_camera = self._get_T_gripper_camera(robot_pose0)

        # --- 2) 궤도상 4개 지점 순회 ---
        for az in MULTIVIEW_AZIMUTHS_DEG:
            camera_pos_target, (rz, ry, rx) = compute_orbit_camera_pose_base(
                object_base_mm, MULTIVIEW_TILT_DEG, az, MULTIVIEW_HEIGHT_ABOVE_OBJECT_MM)
            R_target = zyx_deg_to_rotation_matrix(rz, ry, rx)
            T_base_camera_target = np.eye(4)
            T_base_camera_target[:3, :3] = R_target
            T_base_camera_target[:3, 3] = camera_pos_target
            T_base_gripper_target = T_base_camera_target @ np.linalg.inv(T_gripper_camera)
            gx, gy, gz = T_base_gripper_target[:3, 3]
            grz, gry, grx = rotation_matrix_to_zyx_deg(T_base_gripper_target[:3, :3])

            ik = self.robot.check_reachable(gx, gy, gz, grz, gry, grx)
            if not ik["reachable"]:
                self.get_logger().warn(
                    f"[다중시점] azimuth={az}도 지점 Unreachable - 이 시점 건너뜀.")
                continue

            self.get_logger().info(
                f"[다중시점] azimuth={az}도 지점으로 이동 중... "
                f"({gx:.1f},{gy:.1f},{gz:.1f} / Rz={grz:.1f},Ry={gry:.1f},Rx={grx:.1f})")
            move_result = self.robot.move(gx, gy, gz, grz, gry, grx)
            if move_result.startswith("ERROR"):
                self.get_logger().warn(
                    f"[다중시점] azimuth={az}도 이동 실패({move_result}) - 이 시점 건너뜀.")
                continue

            # 이동 직후 카메라가 완전히 정지하고 새 프레임이 실제로 갱신될 시간을
            # 넉넉히 줌 (기존 1.5초가 부족해서 이동 중/정지 직전의 stale 프레임을
            # 캡처하는 문제가 실측으로 확인됨 - 테이블 거리가 갑자기 4배 이상
            # 멀게 찍히는 식으로 나타남).
            for _ in range(30):
                rclpy.spin_once(self, timeout_sec=0.1)

            pose_i = self.robot.get_pose()
            robot_pose_i = pose_i["cartesian"]
            cloud_i, color_i, table_cam_mm_i, _ = self._capture_and_mask_current_frame()
            if cloud_i is None:
                self.get_logger().warn(f"[다중시점] azimuth={az}도 캡처 실패 - 건너뜀.")
                continue

            # --- Sanity check: 이 시점의 테이블 거리가 기준(정면 시점) 대비 말이
            # 안 되게 다르면(stale/잘못된 프레임 의심) 한 번 더 대기 후 재시도.
            # 그래도 이상하면 이 시점은 병합에서 아예 제외 - 잘못된 내용이 병합되면
            # point cloud에 엉뚱한 조각이 끼어드는 문제가 실측으로 확인됨.
            ref_table_z_m = table_cam_mm0[2] / 1000.0
            if table_cam_mm_i is not None:
                this_table_z_m = table_cam_mm_i[2] / 1000.0
                if abs(this_table_z_m - ref_table_z_m) > STALE_FRAME_TABLE_Z_TOLERANCE_M:
                    self.get_logger().warn(
                        f"[다중시점] azimuth={az}도: 테이블 거리 이상함 "
                        f"({this_table_z_m:.3f}m vs 기준 {ref_table_z_m:.3f}m) - "
                        "stale 프레임 의심, 재시도합니다.")
                    for _ in range(20):
                        rclpy.spin_once(self, timeout_sec=0.1)
                    pose_i = self.robot.get_pose()
                    robot_pose_i = pose_i["cartesian"]
                    cloud_i, color_i, table_cam_mm_i, _ = self._capture_and_mask_current_frame()
                    if cloud_i is None:
                        self.get_logger().warn(f"[다중시점] azimuth={az}도 재시도 캡처 실패 - 건너뜀.")
                        continue
                    if table_cam_mm_i is not None:
                        this_table_z_m = table_cam_mm_i[2] / 1000.0
                        if abs(this_table_z_m - ref_table_z_m) > STALE_FRAME_TABLE_Z_TOLERANCE_M:
                            self.get_logger().warn(
                                f"[다중시점] azimuth={az}도: 재시도해도 여전히 이상함 - "
                                "이 시점은 병합에서 제외합니다.")
                            continue

            merged_base_points.append(to_base_hybrid(cloud_i, robot_pose_i, self.color_image))
            merged_colors.append(color_i)
            view_labels.append(f"az{az}")

        # --- 3) 정면 시점으로 복귀 (다음 파지 실행이 이 자세 기준으로 계속되므로) ---
        self.get_logger().info("[다중시점] 정면 시점으로 복귀 중...")
        x0, y0, z0, rz0, ry0, rx0 = robot_pose0
        self.robot.move(x0, y0, z0, rz0, ry0, rx0)
        for _ in range(15):
            rclpy.spin_once(self, timeout_sec=0.1)

        # --- 3.5) 시점별 테이블 평면 일관성 수치 (스크린샷 대신 숫자로 정합 품질 확인) ---
        try:
            print(f"[평면 일관성] 핸드아이={'오버라이드' if HANDEYE_OVERRIDE_NPY else 'JSON'}, "
                  f"클라우드 intrinsics={'PKL' if (CLOUD_USE_PKL_INTRINSICS and self.pkl_intrinsics) else 'ROS'}, "
                  f"마커병합={'ON' if USE_MARKER_FOR_MERGE else 'OFF'}")
            plane_consistency_report(merged_base_points, view_labels, log=print)
        except Exception as e:
            self.get_logger().warn(f"평면 일관성 리포트 실패({e})")

        # --- 4) 정합(voxel 다운샘플로 중복 정리) + 정면 시점 카메라 좌표계로 재투영 ---
        all_base_points = np.concatenate(merged_base_points, axis=0)
        all_colors = np.concatenate(merged_colors, axis=0)
        self.get_logger().info(
            f"[다중시점] {len(merged_base_points)}개 시점, 정합 전 총 {len(all_base_points)}점")

        pcd_merged = o3d.geometry.PointCloud()
        pcd_merged.points = o3d.utility.Vector3dVector(all_base_points.astype(np.float64))
        pcd_merged.colors = o3d.utility.Vector3dVector(all_colors.astype(np.float64))
        pcd_merged = pcd_merged.voxel_down_sample(voxel_size=MULTIVIEW_MERGE_VOXEL_M)
        self.get_logger().info(f"[다중시점] 정합/다운샘플 후 {len(pcd_merged.points)}점")

        # 나머지 파이프라인(GraspNet, 좌표변환)이 "정면 시점 카메라 좌표계" 기준으로
        # 짜여있으므로, 정합된 베이스 좌표계 point cloud를 다시 그 좌표계로 되돌림.
        merged_base_pts_m = np.asarray(pcd_merged.points)
        merged_colors_final = np.asarray(pcd_merged.colors)
        R_bc0 = T_bc0[:3, :3]
        t_bc0_m = T_bc0[:3, 3] / 1000.0
        merged_cam0_pts_m = (R_bc0.T @ (merged_base_pts_m - t_bc0_m).T).T

        end_points, cloud_o3d = self._finalize_end_points(merged_cam0_pts_m, merged_colors_final)
        self._run_grasp_inference(end_points, cloud_o3d, table_cam_mm0, view_id="orbit_multiview")

    def _carve_views(self, clouds, colors, depths, Ks, T_list, infos, labels, dbg_dir):
        """carve_free_space 실행 + 시점별 제거 통계 출력 + 제거된 점을 시점 색으로 저장(carved_viewcolored.ply).
        통계의 행 = 허공 점을 '만든' 시점, 열 = 그걸 관통해서 본 시점 - 어느 시점이 허공 점을 만드는지 바로 보임."""
        nv = len(clouds)
        usable = [d is not None and k is not None for d, k in zip(depths, Ks)]
        if sum(usable) < 2:
            self.get_logger().warn("[자유공간 카빙] depth가 저장된 시점이 2개 미만 - 건너뜀")
            return clouds, colors
        M_list = [compose_view_to_c0(T_list[i], infos[i] if infos else None) for i in range(nv)]
        keep, contrib = carve_free_space(clouds, [d if u else None for d, u in zip(depths, usable)],
                                         Ks, M_list)
        print(f"\n[자유공간 카빙] 다른 시점이 관통해서 본 점 제거 (깊이여유 {CARVE_DEPTH_TOL_M*1000:.0f}mm, "
              f"옆여유 {CARVE_LATERAL_TOL_M*1000:.0f}mm, {CARVE_MIN_VOTES}표 이상)")
        print("  행=점을 만든 시점, 열=관통 확인한 시점(표 수, 한 점이 여러 시점에 겹쳐 셀 수 있음)")
        print(f"{'시점':<8}{'점수':>7}{'제거':>7}{'비율':>7}   " + "".join(f"{l:>8}" for l in labels))
        for i in range(nv):
            nrm = int((~keep[i]).sum())
            pct = 100.0 * nrm / max(len(clouds[i]), 1)
            print(f"{labels[i]:<8}{len(clouds[i]):>7}{nrm:>7}{pct:>6.1f}%   "
                  + "".join(f"{int(contrib[i, j]):>8}" for j in range(nv)))
        if dbg_dir is not None:
            self._save_debug_clouds(dbg_dir, [c[~k] for c, k in zip(clouds, keep)],
                                    [c[~k] for c, k in zip(colors, keep)], labels, "carved")
            print(f"  제거된 점: {os.path.join(dbg_dir, 'carved_viewcolored.ply')} (시점 색: front 회색, az0 빨강, "
                  "az90 초록, az180 파랑, az270 주황)")
        return [c[k] for c, k in zip(clouds, keep)], [c[k] for c, k in zip(colors, keep)]

    def capture_fixed_views_and_run_inference(self):
        """F키: look-at 궤도 계산 없이, W키로 저장해둔 5개의 완전히 고정된 관절각
        웨이포인트(FIXED_VIEW_NAMES)만 순서대로 오가며 다중시점을 합쳐 GraspNet에 넣음.

        기존 M키(capture_multiview_and_run_inference)와의 차이:
          - 매번 물체 중심을 보고 궤도 자세를 계산 -> 고정 웨이포인트로 이동 (IK/도달성 계산 불필요,
            작업공간이 좁아도 안전. 대신 물체는 이 5개 시점의 공통 시야 안에 있어야 함)
          - 시점마다 마커 검출/핸드아이 역산을 매번 새로 함 -> 미리 캘리브해둔 상대변환
            T_c0_ck(front 카메라 프레임 기준, calibrate_fixed_views_ba.py 결과물)를 그대로 사용.
            없으면 그 자리에서 핸드아이로 1회성 계산해 대체하되(정확도는 기존 M키와 동일),
            경고를 출력함.
          - 정합을 베이스 좌표계로 갔다가 다시 front 카메라 좌표계로 되돌리는 왕복이 없음.
            애초에 front 카메라 좌표계에서 바로 합치므로 그 왕복에서 생기던 수치 오차가 없어짐.
            (베이스 좌표는 [평면 일관성] 리포트를 표시할 때만 참고용으로 잠깐 씀.)
        로봇이 여러 번 움직임 - 주변 확인!"""
        if self.cam_base is None or self.robot is None:
            self.get_logger().warn("로봇/캘리브레이션 연결 없음 - 고정시점 다중시점 캡처 불가.")
            return
        if not all(n in self.fixed_view_joints for n in FIXED_VIEW_NAMES):
            missing = [n for n in FIXED_VIEW_NAMES if n not in self.fixed_view_joints]
            self.get_logger().warn(f"고정 웨이포인트 미완성(부족: {missing}) - W키로 먼저 5개를 저장하세요.")
            return

        # --- 0) front 웨이포인트로 이동 확실히 해두고 시작 (재현성의 핵심) ---
        ok, msg = self._move_to_fixed_view("front")
        if not ok:
            self.get_logger().warn(f"front 웨이포인트 이동 실패({msg}) - 중단.")
            return
        self._settle(FIXED_VIEW_SETTLE_SEC)

        # --- 1) front(=c0) 시점 캡처 ---
        pose0 = self.robot.get_pose()
        robot_pose0 = pose0["cartesian"]
        cloud0, color0, table_cam_mm0, _ = self._capture_and_mask_median()
        if cloud0 is None:
            self.get_logger().warn("front 시점 캡처 실패 - 고정시점 다중시점 캡처 중단.")
            return
        T_bc0 = self.cam_base.get_T_base_camera(robot_pose0)

        merged_c0_points = [cloud0]  # 모두 front(c0) 카메라 좌표계, m 단위로 누적
        merged_colors = [color0]
        view_depths = [getattr(self, "_last_capture_depth_m", None)]   # 자유공간 카빙용(시점별 depth, K)
        view_Ks = [getattr(self, "_last_capture_K", None)]
        view_labels = ["front"]
        cam_T_list = [np.eye(4)]     # 시점별 T_c0_ck(mm) - 촬영거리 리포트용
        zmin_list = [float(np.percentile(cloud0[:, 2], 0.5)) * 1000.0]   # 측정된 최소 유효 z(mm)

        # --- 2) 나머지 4개 고정 웨이포인트 순회 ---
        for name in FIXED_VIEW_NAMES[1:]:
            ok, msg = self._move_to_fixed_view(name)
            if not ok:
                self.get_logger().warn(f"[고정시점] '{name}' 이동 실패({msg}) - 건너뜀.")
                continue
            self.get_logger().info(f"[고정시점] '{name}' 웨이포인트로 이동 중...")
            self._settle(FIXED_VIEW_SETTLE_SEC)

            pose_i = self.robot.get_pose()
            robot_pose_i = pose_i["cartesian"]
            cloud_i, color_i, table_cam_mm_i, _ = self._capture_and_mask_median()
            if cloud_i is None:
                self.get_logger().warn(f"[고정시점] '{name}' 캡처 실패 - 건너뜀.")
                continue

            # stale 프레임 방어 (M키와 동일한 점검 - 고정 웨이포인트라도 카메라 스트림 자체의
            # 지연/오래된 프레임 문제는 여전히 있을 수 있음)
            if table_cam_mm0 is not None and table_cam_mm_i is not None:
                ref_z = table_cam_mm0[2] / 1000.0
                this_z = table_cam_mm_i[2] / 1000.0
                if abs(this_z - ref_z) > STALE_FRAME_TABLE_Z_TOLERANCE_M:
                    self.get_logger().warn(
                        f"[고정시점] '{name}': 테이블 거리 이상함 ({this_z:.3f}m vs 기준 {ref_z:.3f}m) - "
                        "stale 프레임 의심, 재시도합니다.")
                    self._settle(1.0)  # 벽시계 기준 최소 1초 (이전엔 range(20) 스핀 카운트 - 동일한 즉시반환 버그)
                    cloud_i, color_i, table_cam_mm_i, _ = self._capture_and_mask_median()
                    if cloud_i is None:
                        self.get_logger().warn(f"[고정시점] '{name}' 재시도 캡처 실패 - 건너뜀.")
                        continue

            T_c0_ck = self.fixed_view_transforms.get(name)
            if T_c0_ck is not None:
                T_c0_ck = np.asarray(T_c0_ck, dtype=float)
            else:
                if not self._warned_fixed_transform_fallback:
                    self.get_logger().warn(
                        f"[고정시점] '{name}' 상대변환(T_c0_ck) 캘리브 없음 - 핸드아이로 즉석 계산합니다 "
                        "(정확도는 기존 M키 방식과 동일한 수준 - 탑다운 편중 핸드아이 오차가 그대로 남음). "
                        "calibrate_fixed_views_ba.py 실행을 권장.")
                    self._warned_fixed_transform_fallback = True
                T_bck = self.cam_base.get_T_base_camera(robot_pose_i)
                T_c0_ck = np.linalg.inv(T_bc0) @ T_bck

            pts_mm = cloud_i * 1000.0
            pts_c0_mm = (T_c0_ck[:3, :3] @ pts_mm.T).T + T_c0_ck[:3, 3]
            merged_c0_points.append(pts_c0_mm / 1000.0)
            merged_colors.append(color_i)
            view_depths.append(getattr(self, "_last_capture_depth_m", None))
            view_Ks.append(getattr(self, "_last_capture_K", None))
            view_labels.append(name)
            cam_T_list.append(T_c0_ck)
            zmin_list.append(float(np.percentile(cloud_i[:, 2], 0.5)) * 1000.0)

        # --- 3) front로 복귀 (다음 파지 실행이 이 자세 기준으로 계속되므로) ---
        self.get_logger().info("[고정시점] front 시점으로 복귀 중...")
        ok, msg = self._move_to_fixed_view("front")
        if not ok:
            self.get_logger().warn(f"front 복귀 실패({msg}) - 로봇이 마지막 시점 자세에 남아있을 수 있음.")
        for _ in range(15):
            rclpy.spin_once(self, timeout_sec=0.1)

        # --- 3.4) depth 기반 시점 보정: 각 시점을 front 테이블 평면 + 면내 이동(무늬/윗면)에 붙임 ---
        try:
            camera_range_report(cam_T_list, merged_c0_points[0], view_labels, zmin_list, log=print)
        except Exception as e:
            self.get_logger().warn(f"촬영거리 리포트 실패({e})")

        dbg_dir = self._make_debug_dir()
        self._save_debug_clouds(dbg_dir, merged_c0_points, merged_colors, view_labels, "before")
        _refine_infos = None
        if FIXED_VIEW_DEPTH_REFINE and len(merged_c0_points) >= 2:
            try:
                object_consistency_report(merged_c0_points, view_labels, log=print, tag=" - 보정 전")
                merged_c0_points, _refine_infos = refine_views_with_depth(
                    merged_c0_points, view_labels, log=print, colors_list=merged_colors)
            except Exception as e:
                self.get_logger().warn(f"depth 보정 실패({e}) - 캘리브된 변환 결과 그대로 사용")
        if FIXED_VIEW_DEBUG_SAVE and _refine_infos is not None:
            self._append_refine_log(view_labels, _refine_infos)
        self._save_debug_clouds(dbg_dir, merged_c0_points, merged_colors, view_labels, "after", per_view=True)
        if dbg_dir is not None:
            self.get_logger().info(f"[디버그] 시점별 점군 저장: {dbg_dir} (before/after_viewcolored.ply, after_view_*.ply)")

        # --- 3.5) 평면 일관성 리포트 (표시용으로만 잠깐 베이스 좌표계로 변환) ---
        try:
            base_clouds_for_report = []
            for p_c0 in merged_c0_points:
                pts_mm = p_c0 * 1000.0
                pts_base_mm = (T_bc0[:3, :3] @ pts_mm.T).T + T_bc0[:3, 3]
                base_clouds_for_report.append(pts_base_mm / 1000.0)
            print(f"[평면 일관성] (고정시점) 상대변환={'캘리브됨' if self.fixed_view_transforms else '핸드아이 폴백'}, "
                  f"클라우드 intrinsics={'PKL' if (CLOUD_USE_PKL_INTRINSICS and self.pkl_intrinsics) else 'ROS'}")
            plane_consistency_report(base_clouds_for_report, view_labels, log=print)
        except Exception as e:
            self.get_logger().warn(f"평면 일관성 리포트 실패({e})")

        try:
            object_consistency_report(merged_c0_points, view_labels, log=print,
                                      tag=(" - 보정 후" if FIXED_VIEW_DEPTH_REFINE else ""))
        except Exception as e:
            self.get_logger().warn(f"물체 일관성 리포트 실패({e})")

        try:
            registration_residual_report(merged_c0_points, merged_colors, view_labels, log=print)
        except Exception as e:
            self.get_logger().warn(f"정합 잔차 리포트 실패({e})")
        try:
            per_object_residual_report(merged_c0_points, view_labels, _refine_infos, log=print)
        except Exception as e:
            self.get_logger().warn(f"물체별 정합 잔차 리포트 실패({e})")

        # --- 3.6) 자유공간 카빙: 다른 시점이 '관통해서 본' 허공 점 제거 ---
        if FREE_SPACE_CARVE and len(merged_c0_points) >= 2:
            try:
                merged_c0_points, merged_colors = self._carve_views(
                    merged_c0_points, merged_colors, view_depths, view_Ks, cam_T_list, _refine_infos,
                    view_labels, dbg_dir)
            except Exception as e:
                self.get_logger().warn(f"자유공간 카빙 실패({e}) - 카빙 없이 진행")

        # --- 4) 정합(voxel 다운샘플) - front(c0) 카메라 좌표계에서 바로 수행, 왕복 변환 없음 ---
        all_c0_points = np.concatenate(merged_c0_points, axis=0)
        all_colors = np.concatenate(merged_colors, axis=0)
        self.get_logger().info(
            f"[고정시점] {len(merged_c0_points)}개 시점, 정합 전 총 {len(all_c0_points)}점")

        pcd_merged = o3d.geometry.PointCloud()
        pcd_merged.points = o3d.utility.Vector3dVector(all_c0_points.astype(np.float64))
        pcd_merged.colors = o3d.utility.Vector3dVector(all_colors.astype(np.float64))
        pcd_merged = pcd_merged.voxel_down_sample(voxel_size=MULTIVIEW_MERGE_VOXEL_M)
        self.get_logger().info(f"[고정시점] 정합/다운샘플 후 {len(pcd_merged.points)}점")

        merged_cam0_pts_m = np.asarray(pcd_merged.points)
        merged_colors_final = np.asarray(pcd_merged.colors)

        end_points, cloud_o3d = self._finalize_end_points(merged_cam0_pts_m, merged_colors_final)
        self._run_grasp_inference(end_points, cloud_o3d, table_cam_mm0, view_id="fixed5")

    def _diag_prepare(self, out_dir):
        """D키 진단 공용 준비물: intrinsics 변종(ROS/PKL) + 시점 캡처용 _grab_view 클로저.
        기존(궤도)/신규(고정 웨이포인트) 두 진단 방식이 공유함."""
        K_ros = np.array([[self.intrinsics["fx"], 0.0, self.intrinsics["cx"]],
                          [0.0, self.intrinsics["fy"], self.intrinsics["cy"]],
                          [0.0, 0.0, 1.0]])
        variants = {"ROS": (K_ros, np.zeros(5))}
        intr_info = {"ROS": K_ros.tolist(), "image_size": [self.width, self.height]}

        cam_mat = dist_coeffs = obj_pts_by_id = aruco_detector = None
        aruco_ready = False
        if ARUCO_AVAILABLE:
            try:
                cam_mat, dist_coeffs = load_camera_intrinsics(CALIBRATION_FILE)
                cam_mat = np.asarray(cam_mat, dtype=float)
                dist_coeffs = np.asarray(dist_coeffs, dtype=float).reshape(-1)
                obj_pts_by_id = build_marker_object_points()
                aruco_detector = cv2.aruco.ArucoDetector(
                    cv2.aruco.getPredefinedDictionary(ARUCO_DICT), cv2.aruco.DetectorParameters())
                intr_info["PKL"] = cam_mat.tolist()
                intr_info["PKL_dist"] = dist_coeffs.tolist()
                print(f"[진단] intrinsics ROS: fx={K_ros[0,0]:.1f} fy={K_ros[1,1]:.1f} "
                      f"cx={K_ros[0,2]:.1f} cy={K_ros[1,2]:.1f} (이미지 {self.width}x{self.height})")
                print(f"[진단] intrinsics PKL: fx={cam_mat[0,0]:.1f} fy={cam_mat[1,1]:.1f} "
                      f"cx={cam_mat[0,2]:.1f} cy={cam_mat[1,2]:.1f}")
                plausible = (abs(cam_mat[0, 2] - self.width / 2) < 0.1 * self.width and
                             abs(cam_mat[1, 2] - self.height / 2) < 0.1 * self.height)
                if plausible:
                    variants["PKL"] = (cam_mat, dist_coeffs)
                    aruco_ready = True
                    if abs(cam_mat[0, 0] - K_ros[0, 0]) > 0.02 * K_ros[0, 0]:
                        print("[경고] PKL과 ROS의 fx가 2% 이상 다름 - 포인트클라우드(ROS 값)와 마커 자세(PKL 값)가 "
                              "서로 다른 intrinsics를 쓰고 있음")
                else:
                    print("[경고] PKL intrinsics가 현재 이미지 해상도와 안 맞아 보임(cx/cy) - "
                          "마커 기반 변환 체인을 건너뜀. 하이브리드 병합이 잘못된 intrinsics를 쓰고 있을 가능성 큼.")
            except Exception as e:
                print(f"[경고] 마커 체인 준비 실패({e}) - 핸드아이 체인만 진단합니다.")
        else:
            print("[경고] aruco_frame_localize 없음 - 핸드아이 체인만 진단합니다.")

        def _grab_view(name):
            pose = [float(p) for p in self.robot.get_pose()["cartesian"][:6]]
            color = self.color_image.copy()
            cv2.imwrite(os.path.join(out_dir, f"{name}.png"), color)
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            T_bc = self.cam_base.get_T_base_camera(pose)
            v = dict(name=name, pose=pose, T_bc=np.asarray(T_bc, dtype=float), boards={}, T_ws_cam=None)
            # 카메라 광축(로컬 +Z)이 아래(-Z)와 이루는 각 = 0이면 완전 탑다운
            v["tilt"] = float(np.degrees(np.arccos(np.clip(v["T_bc"][:3, 2] @ np.array([0, 0, -1.0]), -1, 1))))
            for vn, (K, d) in variants.items():
                r = charuco_pose_cam(gray, K, d)
                if r is not None:
                    v["boards"][vn] = r
            if aruco_ready:
                ok, cam_pos_ws, R_ws_cam, _, _ = estimate_camera_pose(
                    gray, aruco_detector, cam_mat, dist_coeffs, obj_pts_by_id)
                if ok:
                    T = np.eye(4)
                    T[:3, :3] = np.asarray(R_ws_cam, dtype=float)
                    T[:3, 3] = np.asarray(cam_pos_ws, dtype=float).reshape(3)
                    v["T_ws_cam"] = T
            print(f"[진단] {name}: 기울기 {v['tilt']:.1f}deg, 보드 검출 {list(v['boards'].keys())}, "
                  f"마커 자세 {'OK' if v['T_ws_cam'] is not None else '없음'}")
            return v

        return variants, intr_info, _grab_view

    def _diag_save_and_report(self, out_dir, views, intr_info):
        """진단 결과(이미지는 _grab_view가 이미 저장) + 자세/보드 정보를 json으로
        저장하고 diag_report(HE/MK 체인 일관성)를 출력."""
        try:
            with open(os.path.join(out_dir, "poses.json"), "w") as f:
                json.dump({f"{v['name']}.png": v["pose"] for v in views}, f, indent=1)
            with open(os.path.join(out_dir, "views.json"), "w") as f:
                json.dump(dict(
                    intrinsics=intr_info, handeye_json=HANDEYE_JSON,
                    views=[dict(
                        name=v["name"], pose=v["pose"], tilt=v["tilt"], T_bc=v["T_bc"].tolist(),
                        T_ws_cam=None if v["T_ws_cam"] is None else v["T_ws_cam"].tolist(),
                        boards={k: dict(T_cb=b[0].tolist(), reproj=b[1], n=b[2]) for k, b in v["boards"].items()})
                        for v in views]), f, indent=1)
            print(f"[진단] 이미지/자세/결과 저장: {out_dir}")
        except Exception as e:
            print(f"[진단] 저장 실패({e}) - 리포트는 계속 출력합니다.")
        diag_report(views, intr_info, log=print)

    def diagnose_multiview_consistency(self):
        """D키 진입점. 고정 웨이포인트(W키)가 5개 다 저장돼 있으면 그 고정 관절각으로,
        아니면 예전 방식(물체/보드 중심을 보고 매번 궤도를 계산)으로 진단함.
        고정 웨이포인트 방식을 쓰려면 먼저 W키로 5개를 저장해야 함."""
        if all(n in self.fixed_view_joints for n in FIXED_VIEW_NAMES):
            self._diagnose_fixed_views()
        else:
            self.get_logger().warn(
                "고정 웨이포인트가 5개 미만입니다(W키로 저장 필요) - "
                "기존 궤도(물체/보드 중심 추적) 기반 진단으로 대체합니다.")
            self._diagnose_orbit_legacy()

    def _diagnose_fixed_views(self):
        """D키(고정 웨이포인트 버전): FIXED_VIEW_NAMES 순서로 저장된 고정 관절각을
        오가며 이미지/자세를 저장하고, HE/MK 체인 일관성 + 이번 보드 위치 기준
        시점간 상대변환 T_c0_ck(PnP, front=c0)를 계산해 캘리브값(있으면)과 비교함.
        전제: 보드가 테이블에 고정돼 있고 front 웨이포인트에서 시야에 들어와야 함.
        로봇이 여러 번 움직임 - 주변 확인!"""
        if self.cam_base is None or self.robot is None:
            self.get_logger().warn("로봇/캘리브레이션 연결 없음 - 진단 불가.")
            return
        import time as _time
        out_dir = os.path.join(DIAG_OUT_ROOT, _time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out_dir, exist_ok=True)
        variants, intr_info, _grab_view = self._diag_prepare(out_dir)

        views = []
        for name in FIXED_VIEW_NAMES:
            ok, msg = self._move_to_fixed_view(name)
            if not ok:
                self.get_logger().warn(f"[진단] '{name}' 이동 실패({msg}) - 건너뜀.")
                continue
            self.get_logger().info(f"[진단] '{name}' 웨이포인트로 이동 중...")
            self._settle(FIXED_VIEW_DIAG_SETTLE_SEC)
            views.append(_grab_view(f"view_{name}"))

        front_view = next((v for v in views if v["name"] == "view_front"), None)
        if front_view is None or "ROS" not in front_view["boards"]:
            self.get_logger().warn("front 시점에서 ChArUco 보드 검출 실패 - 결과가 불완전할 수 있음.")

        self.get_logger().info("[진단] front 시점으로 복귀 중...")
        ok, msg = self._move_to_fixed_view("front")
        if not ok:
            self.get_logger().warn(f"[진단] front 복귀 실패({msg})")
        for _ in range(15):
            rclpy.spin_once(self, timeout_sec=0.1)

        self._diag_save_and_report(out_dir, views, intr_info)

        # --- 이번 보드 위치 기준, 시점 간 상대변환 T_c0_ck (PnP, ROS intrinsics) ---
        if front_view is not None and "ROS" in front_view["boards"]:
            print("\n=== 고정시점 간 상대변환 T_c0_ck (이번 보드 위치 기준 PnP, front=c0) ===")
            T_c0_board = front_view["boards"]["ROS"][0]
            for v in views:
                key = v["name"].replace("view_", "")
                if key == "front" or "ROS" not in v["boards"]:
                    continue
                T_ck_board = v["boards"]["ROS"][0]
                T_c0_ck = T_c0_board @ np.linalg.inv(T_ck_board)
                rv = np.degrees(Rotation.from_matrix(T_c0_ck[:3, :3]).as_rotvec())
                line = (f"  {key:<8} t(mm)={np.round(T_c0_ck[:3, 3], 1).tolist()} "
                        f"rot|deg|={np.linalg.norm(rv):.2f}")
                cal = self.fixed_view_transforms.get(key)
                if cal is not None:
                    T_cal = np.asarray(cal, dtype=float)
                    d = np.linalg.inv(T_cal) @ T_c0_ck
                    dt = float(np.linalg.norm(d[:3, 3]))
                    dr = float(np.degrees(np.linalg.norm(Rotation.from_matrix(d[:3, :3]).as_rotvec())))
                    line += f"   [캘리브값 대비 Δ {dt:.1f}mm / {dr:.2f}deg]"
                print(line)
            if not self.fixed_view_transforms:
                print("  (fixed_view_transforms.json 없음 - calibrate_fixed_views_ba.py로 여러 보드 위치를 "
                      "모아 캘리브하면 이 PnP 노이즈가 줄어들고, F키 다중시점의 정합 정확도도 올라감)")

    def _diagnose_orbit_legacy(self):
        """D키(예전 방식): 정면 + 물체/보드 중심 기준 궤도 4시점. 고정 웨이포인트가
        아직 없을 때만 diagnose_multiview_consistency()가 이걸 대신 호출함.
        로봇이 여러 번 움직임 - 주변 확인!"""
        if self.cam_base is None or self.robot is None:
            self.get_logger().warn("로봇/캘리브레이션 연결 없음 - 진단 불가.")
            return
        import time as _time
        out_dir = os.path.join(DIAG_OUT_ROOT, _time.strftime("%Y%m%d_%H%M%S"))
        os.makedirs(out_dir, exist_ok=True)
        variants, intr_info, _grab_view = self._diag_prepare(out_dir)

        # --- 1) 정면(현재) 시점 ---
        v0 = _grab_view("view_front")
        views = [v0]
        if "ROS" not in v0["boards"]:
            self.get_logger().warn("정면 시점에서 ChArUco 보드 검출 실패 - 보드가 시야에 보이게 하고 다시 시도. 중단.")
            return

        if DIAG_TARGET_BASE_MM is not None:
            target_base = np.asarray(DIAG_TARGET_BASE_MM, dtype=float)
        else:
            T_bb0 = v0["T_bc"] @ v0["boards"]["ROS"][0]
            target_base = (T_bb0 @ board_center_in_board_frame_mm())[:3]
        print(f"[진단] 궤도 중심(보드 중심, 베이스 mm): {np.round(target_base, 1)}")

        T_gripper_camera = self._get_T_gripper_camera(v0["pose"])

        # --- 2) 궤도 시점 순회 ---
        for az in DIAG_AZIMUTHS_DEG:
            camera_pos_target, (rz, ry, rx) = compute_orbit_camera_pose_base(
                target_base, DIAG_TILT_DEG, az, DIAG_HEIGHT_MM)
            T_bc_target = np.eye(4)
            T_bc_target[:3, :3] = zyx_deg_to_rotation_matrix(rz, ry, rx)
            T_bc_target[:3, 3] = camera_pos_target
            T_bg_target = T_bc_target @ np.linalg.inv(T_gripper_camera)
            gx, gy, gz = T_bg_target[:3, 3]
            grz, gry, grx = rotation_matrix_to_zyx_deg(T_bg_target[:3, :3])

            ik = self.robot.check_reachable(gx, gy, gz, grz, gry, grx)
            if not ik["reachable"]:
                self.get_logger().warn(f"[진단] azimuth={az}도 Unreachable - 건너뜀.")
                continue
            self.get_logger().info(
                f"[진단] azimuth={az}도 이동 중... ({gx:.1f},{gy:.1f},{gz:.1f} / "
                f"Rz={grz:.1f},Ry={gry:.1f},Rx={grx:.1f})")
            move_result = self.robot.move(gx, gy, gz, grz, gry, grx)
            if move_result.startswith("ERROR"):
                self.get_logger().warn(f"[진단] azimuth={az}도 이동 실패({move_result}) - 건너뜀.")
                continue
            for _ in range(DIAG_SETTLE_SPINS):
                rclpy.spin_once(self, timeout_sec=0.1)
            views.append(_grab_view(f"view_az{az}"))

        # --- 3) 정면 복귀 ---
        self.get_logger().info("[진단] 정면 시점으로 복귀 중...")
        x0, y0, z0, rz0, ry0, rx0 = v0["pose"]
        self.robot.move(x0, y0, z0, rz0, ry0, rx0)
        for _ in range(15):
            rclpy.spin_once(self, timeout_sec=0.1)

        self._diag_save_and_report(out_dir, views, intr_info)

    def capture_fixed_view_waypoint(self):
        """W키: 현재 로봇 관절각을 FIXED_VIEW_NAMES 순서대로 하나씩 저장.
        직접 로봇을 jog(수동 이동)한 뒤 이 키를 눌러야 함 - 자동 이동 없음."""
        if self.robot is None:
            self.get_logger().warn("로봇 연결 없음 - 웨이포인트 저장 불가.")
            return
        missing = [n for n in FIXED_VIEW_NAMES if n not in self.fixed_view_joints]
        if not missing:
            print(f"[웨이포인트] 이미 5개 모두 저장돼 있음: {FIXED_VIEW_NAMES}")
            print(f"  다시 잡으려면 {FIXED_VIEW_JOINTS_JSON} 파일을 지우고 처음부터 하세요.")
            return
        try:
            joints = self.robot.get_pose()["joints"]
        except Exception as e:
            self.get_logger().warn(f"로봇 관절각 조회 실패({e}) - 저장 취소.")
            return
        name = missing[0]
        self.fixed_view_joints[name] = [float(v) for v in joints[:6]]
        try:
            os.makedirs(os.path.dirname(FIXED_VIEW_JOINTS_JSON), exist_ok=True)
            with open(FIXED_VIEW_JOINTS_JSON, "w") as f:
                json.dump(self.fixed_view_joints, f, indent=1, ensure_ascii=False)
        except Exception as e:
            self.get_logger().warn(f"웨이포인트 저장 실패({e})")
            return
        print(f"[웨이포인트] '{name}' 저장 완료: J={np.round(self.fixed_view_joints[name], 2).tolist()}")
        remaining = [n for n in FIXED_VIEW_NAMES if n not in self.fixed_view_joints]
        if remaining:
            print(f"  다음: 로봇을 '{remaining[0]}' 자세로 jog한 뒤 W를 다시 누르세요. (남음: {remaining})")
        else:
            print(f"  5개 모두 저장 완료 -> {FIXED_VIEW_JOINTS_JSON}")
            print("  이제 D키로 재현성 진단, F키로 고정시점 다중시점 캡처를 쓸 수 있습니다.")
            print("  (F키로 최대 정확도를 내려면 그 전에 calibrate_fixed_views_ba.py로 "
                  "T_c0_ck를 캘리브해서 fixed_view_transforms.json을 만들어두세요.)")

    def _move_to_fixed_view(self, name):
        """저장된 고정 웨이포인트로 관절 이동. 반환: (성공여부, 메시지)."""
        joints = self.fixed_view_joints.get(name)
        if joints is None:
            return False, f"웨이포인트 '{name}' 없음 - W키로 먼저 저장하세요."
        try:
            result = self.robot.move_joints(joints)
        except Exception as e:
            return False, f"이동 중 예외({e})"
        if isinstance(result, str) and result.startswith("ERROR"):
            return False, result
        return True, result

    def _settle(self, seconds):
        """rclpy.spin_once(timeout_sec=X)는 처리할 콜백이 이미 대기 중이면 X초를 기다리지
        않고 즉시 반환한다(카메라 스트림처럼 계속 메시지가 들어오는 상황에서 특히 그럼) -
        그래서 "spin_once를 N번 돌린다"는 정해진 시간을 보장하지 않는다(실측: 설계 의도
        4.0초가 실제로는 0.5초 안팎). 대신 실제 경과 시간을 재서 최소 seconds초를
        벽시계로 보장하면서, 그 동안 들어오는 콜백은 계속 처리한다."""
        import time as _time
        t_end = _time.time() + seconds
        while True:
            remaining = t_end - _time.time()
            if remaining <= 0:
                break
            rclpy.spin_once(self, timeout_sec=min(0.05, remaining))

    def build_end_points(self):
        """현재 프레임으로 GraspNet 입력(end_points, cloud) 생성 (단일 시점).
        workspace_mask 대체: RANSAC으로 테이블 평면 제거 -> 물체 점들만 남김."""
        cloud_masked, color_masked, table_centroid_cam_mm, _ = self._capture_and_mask_current_frame()
        if cloud_masked is None:
            return None, None, None
        end_points, cloud_o3d = self._finalize_end_points(cloud_masked, color_masked)
        return end_points, cloud_o3d, table_centroid_cam_mm

    def run_inference(self):
        end_points, cloud, table_centroid_cam_mm = self.build_end_points()
        if end_points is None:
            return
        self._run_grasp_inference(end_points, cloud, table_centroid_cam_mm, view_id="front")

    def _run_grasp_inference(self, end_points, cloud, table_centroid_cam_mm, view_id="unknown"):
        # processing_time: 추론+검증까지만 잰다(시각화/사용자 입력 대기 시간은 알고리즘
        # 처리시간이 아니므로 제외 - draw_geometries 호출 직전에 멈춤).
        import time as _time_mod
        _t0 = _time_mod.time()
        with torch.no_grad():
            pred = self.net(end_points)
            grasp_preds = pred_decode(pred)
        gg_array = grasp_preds[0].detach().cpu().numpy()
        gg = GraspGroup(gg_array)
        # 2026-10-06: GraspNet이 raw 단계부터 0개를 내는 경우(물체가 작아 점이 적을 때 등)를
        # collision 필터 전에 먼저 체크 - 빈 배열에 .min()을 호출해서 죽던 크래시 수정.
        # 지금까지는 항상 raw 후보가 1개 이상이었어서(collision 필터 *후*에만 0이 되는 경우는
        # 바로 아래서 이미 안전하게 처리돼 있었음) 안 드러났던 버그.
        if len(gg) == 0:
            self.get_logger().warn("[검출된 grasp 수: 0] GraspNet이 이 장면에서 후보를 하나도 못 냄 - "
                                   "물체가 너무 작거나 점군이 부족할 수 있음.")
            return
        print(f"[검출된 grasp 수: {len(gg)}] score min={gg.scores.min():.3f} "
              f"max={gg.scores.max():.3f} mean={gg.scores.mean():.3f}")

        if COLLISION_THRESH > 0:
            mfcdetector = ModelFreeCollisionDetector(np.array(cloud.points), voxel_size=VOXEL_SIZE)
            collision_mask = mfcdetector.detect(
                gg, approach_dist=0.05, collision_thresh=COLLISION_THRESH)
            gg = gg[~collision_mask]
            print(f"[collision 필터 후 grasp 수: {len(gg)}]" +
                  (f" score min={gg.scores.min():.3f} max={gg.scores.max():.3f}"
                   if len(gg) > 0 else " (전부 걸러짐)"))

        if len(gg) == 0:
            self.get_logger().warn("표시할 grasp 없음.")
            return

        gg.nms()
        gg.sort_by_score()

        # --- 위치별 비교용 로그: 같은 물체를 가리기 전/후로 비교하려면 장면 전체
        # min/max/mean만으로는 부족함 (물체별 grasp가 섞여서 집계됨). 각 grasp의
        # 3D 위치(테이블/카메라 좌표계, m 단위)를 같이 찍어서, 관심 물체 근처
        # XY 좌표의 grasp들만 골라 score를 비교할 수 있게 함.
        # width는 네트워크 예측값과 point cloud 실측값을 둘 다 찍어서 비교 가능하게 함.
        cloud_points_m = np.asarray(cloud.points)
        print(f"[grasp별 위치/score] (상위 {min(len(gg), GRASP_LOG_TOP_K)}개, score 내림차순)")
        measured_widths_mm = np.full(len(gg), np.nan)
        # 재조정된 grasp 중심(카메라, m) - 기본은 GraspNet 원본, 실측 성공한 항목만 아래에서 덮어씀.
        # GraspNetAPI 내부 배열(gg.grasp_group_array)의 컬럼 레이아웃을 추측해서 직접 덮어쓰면
        # (예: translation이 실제로 다른 컬럼에 있을 경우) 조용히 다른 필드를 망가뜨릴 위험이 있어서,
        # 대신 이 배열을 _select_and_log_grasp와 시각화 쪽에 명시적으로 넘겨서 그쪽에서 쓰게 함
        # (gg 자체는 안 건드림 - 안전하지만, 그 대신 두 곳 모두에서 이 배열을 참조해야 함).
        recentered_centers_m = np.array(gg.translations, dtype=np.float64).copy()
        # 2026-09-29: 실측 폭을 상위 K개가 아니라 전부 잼(출력만 상위 K개). grasp 주변 점만 KD-tree로 잘라서 계산.
        from scipy.spatial import cKDTree
        tree = cKDTree(cloud_points_m)
        crop_r = float(np.linalg.norm([WIDTH_MEASURE_APPROACH_RANGE_M, WIDTH_MEASURE_CLOSING_AXIS_RANGE_M,
                                       WIDTH_MEASURE_THIRD_AXIS_RANGE_M])) + 1e-3
        n_meas_fail = 0
        for i in range(len(gg)):
            t = gg.translations[i]
            near = cloud_points_m[tree.query_ball_point(t, crop_r)]
            w_meas_m, center_m, n_drop = measure_grasp_width_m(near, t, gg.rotation_matrices[i])
            if w_meas_m is None:
                n_meas_fail += 1
            else:
                measured_widths_mm[i] = w_meas_m * 1000.0
                recentered_centers_m[i] = center_m
            if i >= GRASP_LOG_TOP_K:
                continue
            w_net_mm = gg.widths[i] * 1000.0
            w_meas_str = f"{w_meas_m*1000:.1f}mm" if w_meas_m is not None else "측정불가"
            recenter_str = ""
            if w_meas_m is not None:
                recenter_mm = float(np.linalg.norm(center_m - t) * 1000.0)
                if recenter_mm > 0.5:
                    recenter_str = f"  center보정={recenter_mm:.1f}mm"
                if n_drop > 0:
                    recenter_str += f"  떨어진점 {n_drop}개 제외"
            over_limit = " [폭초과]" if (w_meas_m is not None and w_meas_m * 1000.0 > GRIPPER_MAX_OPENING_MM) else ""
            diag_str = ""
            if w_meas_m is not None:
                w_diag_m = measure_grasp_width_diag_m(near, t, gg.rotation_matrices[i], WIDTH_MEASURE_GAP_DIAG_M)
                if w_diag_m is not None:
                    diag_str = f"  width(gap{WIDTH_MEASURE_GAP_DIAG_M*1000:.0f}mm 진단)={w_diag_m*1000:.1f}mm"
                    if w_diag_m * 1000.0 <= GRIPPER_MAX_OPENING_MM < w_meas_m * 1000.0:
                        diag_str += " <- 틈을 좁게 보면 통과! 이빨 사이 틈이 다리처럼 이어졌을 가능성"
            print(f"  grasp[{i:2d}] score={gg.scores[i]:.3f}  "
                  f"pos=(x={t[0]:+.3f}, y={t[1]:+.3f}, z={t[2]:+.3f})  "
                  f"width(네트워크)={w_net_mm:.1f}mm  width(실측)={w_meas_str}{over_limit}{recenter_str}{diag_str}")
        print(f"  (실측 폭: 전체 {len(gg)}개 중 {len(gg) - n_meas_fail}개 성공, 실패 {n_meas_fail}개는 네트워크 폭으로 대체)")

        # 물체별 소속 - 후보를 물체별로 고르게 보여주기 위함
        obj_ids, n_objs = assign_points_to_objects(cloud_points_m, recentered_centers_m)
        if n_objs > 1:
            per = [int((obj_ids == k).sum()) for k in range(n_objs)]
            print(f"  (물체 {n_objs}개 감지 - 물체별 grasp 수 {per}, 소속 없음 {int((obj_ids < 0).sum())}개)")

        # --- Festo 그리퍼 폭 필터(실측값 기준) + 수직 접근 게이트 + 로봇 베이스 좌표 변환 ---
        # 실측 실패한 항목(뒤쪽 순위, GRASP_LOG_TOP_K 밖 등)은 네트워크 값으로 폴백하되
        # 신뢰도가 낮다는 걸 감안해야 함 - 확인되면 로그에 표시.
        widths_for_filter_mm = np.where(
            ~np.isnan(measured_widths_mm), measured_widths_mm, gg.widths * 1000.0)
        valid_idx = np.where(widths_for_filter_mm <= GRIPPER_MAX_OPENING_MM)[0]
        # P0/P1 로깅: 폭에서 이미 탈락한 후보 - 뒤 단계(tilt/clearance/IK)는 아예 안 거치므로
        # 여기서 바로 기록. _select_and_log_grasp 안에서 거치는 후보와 안 겹치게 valid_idx 밖만.
        _elapsed_so_far = _time_mod.time() - _t0
        width_rejected = set(range(len(gg))) - set(valid_idx.tolist())
        for _idx in width_rejected:
            self.logger.log_candidate(
                object_id=self.scene_object_id, scene_id=self.scene_id, view_id=view_id,
                grasp_id=int(_idx), object_cluster_id=int(obj_ids[_idx]) if obj_ids is not None else -1,
                grasp_score=float(gg.scores[_idx]), measured_grasp_width_mm=float(widths_for_filter_mm[_idx]),
                clearance_ok="", clearance_reason="", approach_angle_deg="",
                ik_result="not_checked", verification_result="reject", failure_reason="width",
                processing_time_s=round(_elapsed_so_far, 3))
        candidates = None
        if len(valid_idx) == 0:
            self.get_logger().warn(
                f"그리퍼 개폭({GRIPPER_MAX_OPENING_MM}mm) 이하인 grasp가 없음 - 좌표변환 스킵.")
        else:
            # valid_idx는 gg가 이미 score 내림차순 정렬된 상태라 그 순서 그대로 유지됨
            candidates = self._select_and_log_grasp(
                gg, valid_idx, table_centroid_cam_mm, widths_for_filter_mm, recentered_centers_m,
                cloud_points_m=cloud_points_m, obj_ids=obj_ids, view_id=view_id,
                proc_start_time=_t0)

        # 시각화가 네트워크 원본 width로 그려지면 실제보다 훨씬 커 보임(실측 대비
        # 1.5~1.7배 과대예측 확인됨) - 실행 후보 판단에 쓰는 실측값으로 grasp_group
        # 자체의 width 컬럼(index 1, GraspGroup 내부 표현은 m 단위)을 덮어써서
        # 시각화도 실제 크기로 보이게 함. widths_for_filter_mm은 이미 실측 우선 +
        # 실측 실패시 네트워크값 대체가 반영된 배열이라 그대로 재사용.
        gg.grasp_group_array[:, 1] = widths_for_filter_mm / 1000.0

        # 상위 50개를 다 그리면(예전 방식) 콘솔의 [0]~[N] 번호랑 화면 속 어느
        # 그리퍼가 대응하는지 알 수 없음 - 콘솔에 실제로 나열되는 후보(candidates)만,
        # 각각 다른 색+번호 라벨로 그림. 팔레트는 최대 MAX_CANDIDATES_TO_OFFER(5)개 기준.
        CANDIDATE_COLOR_PALETTE = [
            (1.0, 0.0, 0.0),   # 0: 빨강
            (0.0, 0.75, 0.0),  # 1: 초록
            (0.0, 0.35, 1.0),  # 2: 파랑
            (1.0, 0.6, 0.0),   # 3: 주황
            (0.7, 0.0, 0.9),   # 4: 보라
        ]
        vis_geoms = [cloud]
        if candidates:
            for i, c in enumerate(candidates):
                color = CANDIDATE_COLOR_PALETTE[i % len(CANDIDATE_COLOR_PALETTE)]
                idx = int(c["idx"])
                grasp_single = gg[idx]
                gripper_mesh = grasp_single.to_open3d_geometry(color=color)
                t_orig_m = gg.translations[idx]
                if recentered_centers_m is not None and idx < len(recentered_centers_m):
                    t_cam_m = recentered_centers_m[idx]
                    # gg 내부 배열(GraspNetAPI 레이아웃을 추측해야 함)은 안 건드리고, 이미
                    # 만들어진 메시만 재조정 델타만큼 옮김 - 화면에 보이는 그리퍼 위치가
                    # 실제로 로봇에 보내는 t_cam_m(위 _select_and_log_grasp에서 쓴 값)과 같아짐.
                    gripper_mesh.translate(tuple(float(v) for v in (t_cam_m - t_orig_m)), relative=True)
                else:
                    t_cam_m = t_orig_m
                vis_geoms.append(gripper_mesh)

                try:
                    text_mesh = o3d.t.geometry.TriangleMesh.create_text(
                        str(i), depth=2).to_legacy()
                    text_mesh.paint_uniform_color(color)
                    text_mesh.scale(0.0004, center=text_mesh.get_center())
                    text_mesh.translate(
                        (float(t_cam_m[0]), float(t_cam_m[1]) - 0.04, float(t_cam_m[2])),
                        relative=False)
                    vis_geoms.append(text_mesh)
                except Exception:
                    pass  # 구버전 Open3D는 3D 텍스트 미지원 - 아래 콘솔 색상 범례로 대체


            print("=== 3D 시각화 색상 범례 (콘솔 번호와 동일) ===")
            color_names = ["빨강", "초록", "파랑", "주황", "보라"]
            for i in range(len(candidates)):
                print(f"  [{i}] = {color_names[i % len(color_names)]}")

        # 점군이 카메라 광학 좌표계(X=오른쪽, Y=아래, Z=전방/깊이)라서, Y-업을 기본으로 가정하는
        # Open3D 기본 카메라로 열면 매번 상하가 뒤집힌 채로 뜸 - up을 -Y로 명시해서 고침.
        o3d.visualization.draw_geometries(vis_geoms, front=[0.0, 0.0, -1.0], up=[0.0, -1.0, 0.0])

        # 시각화 창을 닫은 뒤에 실행 여부를 물어봄 - 눈으로 확인 먼저, 실행은 그 다음
        if not candidates:
            return
        if self.robot is None:
            self.get_logger().info("(로봇 연결 없음 - 계산 결과만 확인, 실행은 건너뜀)")
            return

        # 2026-10-06: 자동 추천 추가 - ik_result="reachable"인 것 중 score 최고(=목록에서 가장 먼저
        # 나오는 것, candidates는 이미 score 내림차순). unreachable/unreachable_approach는 실측으로
        # 두 번 다 예측대로 실패했던 걸 확인했으므로 자동 추천에서 제외. tilt/깊이 등 아직 실측으로
        # 안 밝혀진 기준은 추천 규칙에 안 섞음 - 검증 안 된 추측으로 더 나쁜 걸 고를 위험 방지.
        # 실행 여부 확인(y/n)은 그대로 유지 - 후보 "선택"만 자동화, 로봇 "실행"은 여전히 사람 승인 필요.
        auto_idx = next((i for i, c in enumerate(candidates) if c.get("ik_result") == "reachable"), None)
        if auto_idx is not None:
            prompt = (f"위 후보 중 몇 번을 시도할까요? "
                      f"(0~{len(candidates)-1}, Enter=자동추천 [{auto_idx}]번, 그 외 입력 시 취소): ")
        else:
            prompt = (f"위 후보 중 몇 번을 시도할까요? "
                      f"(0~{len(candidates)-1}, 자동추천 가능한 후보 없음, 그 외 입력 시 취소): ")
        answer = input(prompt).strip()
        if answer == "" and auto_idx is not None:
            chosen = auto_idx
        elif answer.isdigit() and 0 <= int(answer) < len(candidates):
            chosen = int(answer)
        else:
            self.get_logger().info("취소됨.")
            return
        c = candidates[chosen]
        self._confirm_and_pick_place(c["x"], c["y"], c["z"], c["rz"], c["ry"], c["rx"],
                                     grasp_id=int(c["idx"]), view_id=view_id)

    def _log_candidate_verification(self, idx, obj, gg, widths_for_filter_mm, view_id,
                                    proc_start_time, **kw):
        """_select_and_log_grasp 루프 안 여러 탈락 지점에서 반복되는 로깅 호출을 한 곳으로 모음.
        판정 로직에는 관여하지 않음 - 이미 정해진 결과를 받아서 기록만 함."""
        import time as _time_mod2
        elapsed = (_time_mod2.time() - proc_start_time) if proc_start_time is not None else ""
        self.logger.log_candidate(
            object_id=self.scene_object_id, scene_id=self.scene_id, view_id=view_id,
            grasp_id=int(idx), object_cluster_id=int(obj),
            grasp_score=float(gg.scores[idx]), measured_grasp_width_mm=float(widths_for_filter_mm[idx]),
            processing_time_s=round(elapsed, 3) if elapsed != "" else "", **kw)

    def _select_and_log_grasp(self, gg, valid_idx, table_centroid_cam_mm, widths_for_filter_mm,
                              centers_for_grasp_m=None, cloud_points_m=None, obj_ids=None,
                              view_id="unknown", proc_start_time=None):
        """폭 필터를 통과한 후보들을 score 순으로 훑으면서 접근 기울기 + 그리퍼 몸체 간섭 + Z안전을
        통과한 후보를 모으고, 물체별로 MAX_CANDIDATES_PER_OBJECT개씩 먼저 자리를 보장해서 최대
        MAX_CANDIDATES_TO_OFFER개를 딕셔너리 리스트로 반환 (score 내림차순). 실행할 후보는 사람이 고름 -
        1등이 Unreachable 등으로 실패하면 다음 후보로 넘어가 볼 수 있게. 통과 후보가 없으면 None.
        여기서는 로봇에 명령을 보내지 않음.

        centers_for_grasp_m: measure_grasp_width_m로 재조정한 grasp 중심(카메라, m, gg와 같은 순서).
        None이거나 범위 밖이면 gg.translations[idx](GraspNet 원본)를 씀.
        cloud_points_m: 카메라 좌표계 점군(m) - 테이블 평면 추정과 몸체 간섭 검사에 씀(None이면 둘 다 생략,
        테이블 평면은 table_centroid 높이로 대체).
        obj_ids: grasp별 물체 번호(assign_points_to_objects, -1 = 소속 없음).

        2026-09-29: 오일러 Ry/Rx 게이트 -> 접근축 기울기(MAX_APPROACH_TILT_DEG) + gripper_clearance로 교체.
        평행 그리퍼의 두 대칭 표현(접근축 기준 180도 회전)은 손목 카메라가 반대편에 오므로, 둘 다 간섭을
        검사해서 통과한 것 중 현재 Rz와 가까운 쪽을 씀(예전엔 Rz만 보고 골랐음)."""
        if self.cam_base is None or self.robot is None:
            self.get_logger().info(
                "(좌표변환 비활성 상태 - camera_base_transform/로봇 연결 확인 필요)")
            return
        try:
            pose = self.robot.get_pose()
            robot_pose = pose["cartesian"]
            current_joints = pose["joints"]
            if robot_pose is None:
                self.get_logger().warn("로봇 GETPOS가 cartesian 값을 안 줌 - 좌표변환 스킵.")
                return
        except Exception as e:
            self.get_logger().warn(f"로봇 pose 조회 실패({e}) - 좌표변환 스킵.")
            return

        T_bc = self.cam_base.get_T_base_camera(robot_pose)

        # 테이블 바닥 높이(베이스 좌표 Z) - Z 안전 하한 계산용
        table_base_z_mm = None
        if table_centroid_cam_mm is not None:
            table_base_mm = self.cam_base.camera_point_to_base(table_centroid_cam_mm, robot_pose)
            table_base_z_mm = table_base_mm[2]

        # 몸체 간섭 검사용: 점군/테이블 평면을 베이스 좌표(mm)로
        cloud_base_mm, table_plane_base = None, None
        if cloud_points_m is not None and len(cloud_points_m) > 0:
            cloud_base_mm = (np.asarray(cloud_points_m) * 1000.0) @ T_bc[:3, :3].T + T_bc[:3, 3]
            try:
                n_c, d_c, _ = _oriented_plane(np.asarray(cloud_points_m))
                n_b = T_bc[:3, :3] @ n_c
                d_b = d_c * 1000.0 - float(n_b @ T_bc[:3, 3])
                if n_b[2] < 0.9:
                    self.get_logger().warn(f"테이블 법선(베이스)이 수직과 {np.degrees(np.arccos(np.clip(n_b[2], -1, 1))):.0f}도 "
                                           "어긋남 - 평면 추정 의심, 테이블 높이 기준으로 대체")
                else:
                    table_plane_base = (n_b, d_b)
            except Exception as e:
                self.get_logger().warn(f"테이블 평면 추정 실패({e})")
        if table_plane_base is None and table_base_z_mm is not None:
            table_plane_base = (np.array([0.0, 0.0, 1.0]), -float(table_base_z_mm))
        if GRIPPER_CLEARANCE_CHECK and not GRIPPER_GEOMETRY_MEASURED:
            self.get_logger().warn("[몸체 간섭] 그리퍼/카메라 치수가 자리표시값임(GRIPPER_GEOMETRY_MEASURED=False) - "
                                   "실측해서 GRIPPER_BODY_BOXES를 고치기 전까지 간섭 판정은 참고용")
        sweep_mm = LIFT_HEIGHT_MM if GRIPPER_SWEEP_MODE in ("world_z", "approach") else 0.0

        # 축 관례 재배치 행렬: GraspNet의 R_cam 열은 (0=접근, 1=닫힘, 2=제3축) 순서인데,
        # 실제 로봇 TCP는 (로컬 X=닫힘, 로컬 Z=접근, settool_gripper.py의 146mm가
        # Z축 방향이라는 사실 + 2026-09 실측으로 로컬 X가 닫히는 방향임을 확인)
        # 순서가 달라서, 지금까지 R_cam을 그대로 로봇 명령으로 써왔던 게 축이
        # 뒤섞인 상태였음(Ry가 커질수록 "위아래로 닫히려는" 증상으로 나타남).
        # 아래 PERM으로 열 순서를 (닫힘,제3축,접근) = (로봇 X,Y,Z)에 맞게 재배치.
        # 유효한 회전(반사 아님, det=+1)임을 별도로 검증함.
        AXIS_REMAP_PERM = np.array([[0, 0, 1],
                                     [1, 0, 0],
                                     [0, 1, 0]], dtype=float)

        def _angdiff(a, b):
            return abs(((a - b + 180) % 360) - 180)

        passing = []
        rej = {"tilt": 0, "clearance": 0, "z_abs": 0}
        rej_examples = []
        current_rz = robot_pose[3]
        # 간섭 검사 비용 제한: 물체(소속 없음 포함)마다 통과 후보가 MAX_CANDIDATES_TO_OFFER개 모이면 그 물체의
        # 나머지는 건너뜀. 전체 개수로 끊으면 점수 높은 물체가 자리를 다 채워 작은 물체는 검사조차 못 받음.
        per_obj_pass = {}

        for idx in valid_idx:
            obj = int(obj_ids[idx]) if obj_ids is not None and idx < len(obj_ids) else -1
            if per_obj_pass.get(obj, 0) >= MAX_CANDIDATES_TO_OFFER:
                continue
            if centers_for_grasp_m is not None and idx < len(centers_for_grasp_m):
                t_cam_m = centers_for_grasp_m[idx]
            else:
                t_cam_m = gg.translations[idx]
            R_cam = gg.rotation_matrices[idx]
            point_cam_mm = (t_cam_m[0] * 1000.0, t_cam_m[1] * 1000.0, t_cam_m[2] * 1000.0)
            p_base_mm = self.cam_base.camera_point_to_base(point_cam_mm, robot_pose)
            R_cam_robot_axes = R_cam @ AXIS_REMAP_PERM  # GraspNet 축 -> 로봇 TCP 축 순서로 재배치
            R_base = T_bc[:3, :3] @ R_cam_robot_axes

            tilt = approach_tilt_deg(R_base)
            if tilt > MAX_APPROACH_TILT_DEG:
                rej["tilt"] += 1
                self._log_candidate_verification(
                    idx, obj, gg, widths_for_filter_mm, view_id, proc_start_time,
                    clearance_ok="", clearance_reason="", approach_angle_deg=tilt,
                    ik_result="not_checked", verification_result="reject", failure_reason="tilt",
                    insertion_depth_mm="", floor_clipped="")
                continue

            # --- TCP 삽입 깊이 보정: 월드 Z가 아니라 이 후보의 실제 접근축
            # (R_base의 3번째 열, base 좌표계) 방향으로 투영해서 x,y,z 모두 반영.
            # 수직 자세면 접근축이 거의 (0,0,-1)이라 예전(z만 -32)과 동일하게 동작함.
            # 깊이 자체도 이제 후보별 GraspNet 예측값(gg.depths)을 씀 - 안전 범위로 clip.
            try:
                raw_depth_mm = float(gg.depths[idx]) * 1000.0
            except Exception:
                raw_depth_mm = float("nan")
            if not np.isfinite(raw_depth_mm) or raw_depth_mm <= 0:
                insertion_depth_mm = GRASP_INSERTION_DEPTH_MM
                raw_depth_mm_log = ""  # GraspNet 값 자체가 비정상 - "원본이 몇이었다"라고 할 게 없음
            else:
                insertion_depth_mm = float(np.clip(raw_depth_mm, GRASP_INSERTION_DEPTH_MIN_MM,
                                                    GRASP_INSERTION_DEPTH_MAX_MM))
                raw_depth_mm_log = raw_depth_mm  # clip되기 전 GraspNet 원본 예측값 - 상한이 실제로
                                                  # 뭔가를 깎고 있는지 확인하려고 별도로 남김
            approach_dir_base = R_base[:, 2]
            corrected_xyz = np.array(p_base_mm) + insertion_depth_mm * approach_dir_base
            x_final, y_final, z_final = corrected_xyz
            floor_clipped = False
            if table_base_z_mm is not None:
                z_floor = table_base_z_mm - Z_SAFETY_MARGIN_MM
                if z_final < z_floor:
                    z_final = z_floor
                    floor_clipped = True
            if z_final < TABLE_SAFE_MIN_Z_MM:
                rej["z_abs"] += 1
                self._log_candidate_verification(
                    idx, obj, gg, widths_for_filter_mm, view_id, proc_start_time,
                    clearance_ok="", clearance_reason="", approach_angle_deg=tilt,
                    ik_result="not_checked", verification_result="reject", failure_reason="z_abs",
                    insertion_depth_mm=insertion_depth_mm, floor_clipped=floor_clipped)
                continue  # 이 후보는 절대 하한 위반 - 후보 목록에서 아예 제외
            tcp = np.array([x_final, y_final, z_final])

            # 평행 그리퍼는 닫히는 축(로봇 로컬 X,Y)을 둘 다 반대 부호로 뒤집어도
            # 물리적으로 동일한 파지가 됨(대칭) - 두 표현 중 간섭 없는 것, 그중 현재 Rz와 가까운 쪽 채택.
            reps = []
            for Rb in (R_base, R_base @ np.diag([-1.0, -1.0, 1.0])):
                rz_, ry_, rx_ = rotation_matrix_to_zyx_deg(Rb)
                ok, why = True, None
                if GRIPPER_CLEARANCE_CHECK:
                    if GRIPPER_SWEEP_MODE == "world_z":
                        sdir = np.array([0.0, 0.0, 1.0])
                    elif GRIPPER_SWEEP_MODE == "approach":
                        sdir = -Rb[:, 2]
                    else:
                        sdir = None
                    ok, why = gripper_clearance(Rb, tcp, cloud_base_mm, table_plane_base, sdir, sweep_mm)
                reps.append((ok, why, _angdiff(rz_, current_rz), (rz_, ry_, rx_)))
            clear = [r for r in reps if r[0]]
            if not clear:
                rej["clearance"] += 1
                if len(rej_examples) < 3:
                    rej_examples.append(f"idx{idx}(기울기 {tilt:.0f}도): {reps[0][1]}")
                self._log_candidate_verification(
                    idx, obj, gg, widths_for_filter_mm, view_id, proc_start_time,
                    clearance_ok=False, clearance_reason=(reps[0][1] or ""), approach_angle_deg=tilt,
                    ik_result="not_checked", verification_result="reject", failure_reason="clearance",
                    insertion_depth_mm=insertion_depth_mm, floor_clipped=floor_clipped)
                continue
            rz, ry, rx = min(clear, key=lambda r: r[2])[3]

            passing.append({
                "idx": idx, "score": gg.scores[idx], "width_mm": widths_for_filter_mm[idx],
                "x": x_final, "y": y_final, "z": z_final,
                "rz": rz, "ry": ry, "rx": rx, "floor_clipped": floor_clipped, "tilt_deg": tilt,
                "obj": obj, "insertion_depth_mm": insertion_depth_mm, "raw_depth_mm": raw_depth_mm_log,
                "approach_dir_base": approach_dir_base,  # 호버(접근) 지점 IK 체크에 재사용 -
                                                          # 대칭 뒤집기(diag([-1,-1,1]))는 이 3번째 열을 안 건드려서
                                                          # 어느 쪽이 채택되든 그대로 유효함
            })
            per_obj_pass[obj] = per_obj_pass.get(obj, 0) + 1

        print(f"[후보 필터] 폭 통과 {len(valid_idx)}개 중: 기울기 초과 {rej['tilt']}, "
              f"몸체/경로 간섭 {rej['clearance']}, 절대 Z 하한 {rej['z_abs']} 탈락, 통과 {len(passing)}개 "
              f"(물체별 {dict(sorted(per_obj_pass.items()))}, -1 = 소속 없음)")
        for ex in rej_examples:
            print(f"    간섭 예: {ex}")
        candidates = pick_candidates_per_object(passing, MAX_CANDIDATES_TO_OFFER, MAX_CANDIDATES_PER_OBJECT)

        if not candidates:
            self.get_logger().warn(
                "기울기/몸체 간섭/Z안전 조건을 통과한 grasp가 없음 - 이 물체는 지금 조건으로는 접근 불가 "
                "(Move/Push로 위치를 바꾼 뒤 재시도하는 로직은 아직 미구현).")
            return None

        # 각 후보에 대해 실제 IK 확인 + J6 변화량 계산 (로봇은 안 움직임).
        # "도달 가능"과 "J6이 크게 안 돌아도 된다"는 별개 조건이라 둘 다 표시함 -
        # 도달은 가능해도 J6이 크게 돌아야 하는 해가 나올 수 있음.
        # 2026-10-06: 최종 파지 지점뿐 아니라 "호버(접근) 지점"도 같이 확인함 -
        # PICKPLACE는 STEP:approach_grasp에서 최종 지점이 아니라 그 지점에서 접근축
        # 반대로 LIFT_HEIGHT_MM만큼 뺀 지점(tcp_server_zeus.py의 p_grasp_approach와 동일 계산식)을
        # 먼저 들르는데, 지금까지는 이 지점의 IK를 한 번도 확인 안 해서 "최종 지점은 도달
        # 가능"으로 통과시킨 후보가 실제 실행에서 호버 단계부터 Unreachable로 실패하는 일이 있었음
        # (기울어진 자세일수록 호버 지점이 가동범위 밖으로 더 잘 빠짐).
        for c in candidates:
            ik_final = self.robot.check_reachable(c["x"], c["y"], c["z"], c["rz"], c["ry"], c["rx"])
            hover = (np.array([c["x"], c["y"], c["z"]])
                    - LIFT_HEIGHT_MM * np.asarray(c["approach_dir_base"]))
            ik_hover = self.robot.check_reachable(hover[0], hover[1], hover[2], c["rz"], c["ry"], c["rx"])

            def _state(ik):
                if ik["reachable"] is None:
                    return "unknown"
                return "reachable" if ik["reachable"] else "unreachable"
            s_final, s_hover = _state(ik_final), _state(ik_hover)

            if s_final == "unreachable":
                c["ik_note"] = "[Unreachable(최종 지점)]"
                c["ik_result"] = "unreachable"
            elif s_hover == "unreachable":
                c["ik_note"] = "[Unreachable(호버 지점 - 접근 단계에서 실패 예상)]"
                c["ik_result"] = "unreachable_approach"
            elif s_final == "unknown" or s_hover == "unknown":
                c["ik_note"] = "[IK 확인 불가(구버전 서버?)]"
                c["ik_result"] = "unknown"
            else:
                c["ik_result"] = "reachable"
                j6_target = ik_final["joints"][5]
                j6_current = current_joints[5] if current_joints else None
                if j6_current is not None:
                    j6_diff = abs(((j6_target - j6_current + 180) % 360) - 180)
                    if j6_diff > J6_SWING_WARN_DEG:
                        c["ik_note"] = f"[IK 가능, J6 {j6_diff:.0f}도 회전 필요 - 주의]"
                    else:
                        c["ik_note"] = f"[IK 가능, J6 변화 {j6_diff:.0f}도]"
                else:
                    c["ik_note"] = "[IK 가능]"

        # P0/P1 로깅: 기하 검증(폭/기울기/간섭)을 통과한 모든 후보를 기록.
        # MAX_CANDIDATES_TO_OFFER/MAX_CANDIDATES_PER_OBJECT 한도 때문에 pick_candidates_per_object에서
        # 빠진 것들은 IK를 아예 안 물어봤으므로(실제로 안 한 일을 했다고 안 적음) not_checked로 남김.
        _offered_ik = {int(c["idx"]): c["ik_result"] for c in candidates}
        for p in passing:
            pidx = int(p["idx"])
            if pidx in _offered_ik:
                self._log_candidate_verification(
                    pidx, p["obj"], gg, widths_for_filter_mm, view_id, proc_start_time,
                    clearance_ok=True, clearance_reason="", approach_angle_deg=p["tilt_deg"],
                    ik_result=_offered_ik[pidx], verification_result="pass", failure_reason="",
                    insertion_depth_mm=p["insertion_depth_mm"], floor_clipped=p["floor_clipped"])
            else:
                self._log_candidate_verification(
                    pidx, p["obj"], gg, widths_for_filter_mm, view_id, proc_start_time,
                    clearance_ok=True, clearance_reason="", approach_angle_deg=p["tilt_deg"],
                    ik_result="not_checked", verification_result="pass", failure_reason="capped",
                    insertion_depth_mm=p["insertion_depth_mm"], floor_clipped=p["floor_clipped"])

        print(f"=== 실행 가능한 grasp 후보 {len(candidates)}개 (score 내림차순) ===")
        for i, c in enumerate(candidates):
            print(f"  [{i}] score={c['score']:.3f}  width={c['width_mm']:.1f}mm  "
                  f"pos(mm)=({c['x']:.1f}, {c['y']:.1f}, {c['z']:.1f})  "
                  f"rot(deg)=(Rz={c['rz']:.1f}, Ry={c['ry']:.1f}, Rx={c['rx']:.1f})  "
                  f"기울기={c['tilt_deg']:.0f}도  삽입깊이={c['insertion_depth_mm']:.0f}mm  "
                  f"물체#{c['obj'] if c['obj'] >= 0 else '?'}  "
                  f"{c['ik_note']}"
                  + (" [Z클리핑됨]" if c["floor_clipped"] else ""))

        return candidates

    def _confirm_and_pick_place(self, gx, gy, gz, rz, ry, rx, grasp_id=-1, view_id="unknown"):
        px, py, pz = gx + PLACE_DX_MM, gy + PLACE_DY_MM, gz

        print("\n=== Pick & Place 계획 (GraspNet) ===")
        print(f"Grasp 지점 (베이스, mm): ({gx:.2f}, {gy:.2f}, {gz:.2f})")
        print(f"Place 지점 (베이스, mm): ({px:.2f}, {py:.2f}, {pz:.2f})"
              + (f"  [+X {PLACE_DX_MM:.0f}mm]" if PLACE_DX_MM != 0 or PLACE_DY_MM != 0 else "  [제자리]"))
        print(f"Orientation: Rz={rz:.2f} Ry={ry:.2f} Rx={rx:.2f} (GraspNet 예측, 이 위치에서 미검증)")
        print(f"접근/후퇴 높이: +{LIFT_HEIGHT_MM:.0f}mm")
        answer = input("이 계획대로 실행할까요? (y = 실행 / n = 취소): ").strip().lower()

        if answer != "y":
            self.get_logger().info("Pick & Place 취소됨.")
            return

        self.get_logger().info("PICKPLACE 명령 전송...")
        result = self.robot.pick_and_place(
            gx, gy, gz, rz, ry, rx,
            dx=PLACE_DX_MM, dy=PLACE_DY_MM, lift=LIFT_HEIGHT_MM
        )

        if result.startswith("ERROR"):
            self.get_logger().error(f"PICKPLACE 실패: {result}")
            _fail_reason = "motion_execution"
            _success = False
        else:
            self.get_logger().info("PICKPLACE 완료.")
            _fail_reason = ""
            _success = None  # 실제로 집혔는지는 코드가 모름 - 아래에서 사람에게 물어봄

        # P0/P1 로깅: "그리퍼가 닫혔는지"가 아니라 "실제로 들어올려 유지됐는지"를 사람이 직접 답하게 함
        # (자동 판정 장치가 없어서 - 지어내지 않음). PICKPLACE 자체가 ERROR면 이미 실패가 명백하므로 안 물어봄.
        if _success is None:
            ans = input("실제로 파지에 성공했나요? (y/n/엔터=모름): ").strip().lower()
            if ans == "y":
                _success = True
            elif ans == "n":
                _success = False
                _reason = input("실패 원인(선택, 예: dropped/slipped/missed, 엔터=미상): ").strip()
                _fail_reason = _reason or "unspecified"
            else:
                _success = ""  # 모름 - 빈 칸으로 남김(실패로 단정하지 않음)
        self.logger.log_execution(
            object_id=self.scene_object_id, scene_id=self.scene_id, view_id=view_id,
            grasp_id=grasp_id, execution_result=result, grasp_success=_success,
            failure_reason=_fail_reason)

        self.get_logger().info("관측 자세(홈)로 복귀 중...")
        home_result = self.robot.move_joints(HOME_JOINTS)
        if home_result.startswith("ERROR"):
            self.get_logger().error(f"복귀 실패: {home_result} (수동으로 홈 자세로 옮겨주세요)")
        else:
            self.get_logger().info("복귀 완료.")

    def spin_loop(self):
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)
            if self.color_image is not None:
                cv2.imshow("live view (SPACE=capture, M=multiview, D=diagnose, "
                          "W=fixed-view waypoint, F=fixed-view multiview, O=object/scene id, "
                          "H=home/top-down, ESC=quit)", self.color_image)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                if self.intrinsics is None or self.depth_image is None or self.color_image is None:
                    self.get_logger().warn("카메라 데이터가 아직 준비되지 않았습니다.")
                    continue
                self.get_logger().info("캡처 -> GraspNet 추론 중...")
                self.run_inference()
            elif key in (ord('m'), ord('M')):
                if self.intrinsics is None or self.depth_image is None or self.color_image is None:
                    self.get_logger().warn("카메라 데이터가 아직 준비되지 않았습니다.")
                    continue
                self.get_logger().info(
                    "다중시점 캡처 시작 (로봇이 여러 번 움직입니다 - 주변 확인!)...")
                self.capture_multiview_and_run_inference()
            elif key in (ord('d'), ord('D')):
                if self.intrinsics is None or self.color_image is None:
                    self.get_logger().warn("카메라 데이터가 아직 준비되지 않았습니다.")
                    continue
                self.get_logger().info(
                    "진단 모드 시작 (로봇이 여러 번 움직입니다 - 주변 확인! 보드는 테이블에 고정)...")
                self.diagnose_multiview_consistency()
            elif key in (ord('h'), ord('H')):
                # 탑다운/홈 자세로 즉시 이동 - PICKPLACE 뒤 복귀 때 쓰던 HOME_JOINTS를 그대로 재사용.
                # zeus_keyboard_teleop.py로 매번 따로 이동시키던 걸 이 노드 안에서 바로 할 수 있게 함.
                if self.robot is None:
                    self.get_logger().warn("로봇 연결 없음 - 이동 불가.")
                    continue
                print(f"\n[홈/탑다운 이동] 목표 조인트: {HOME_JOINTS}")
                answer = input("이 자세로 이동할까요? (y = 실행 / n = 취소): ").strip().lower()
                if answer != "y":
                    self.get_logger().info("취소됨.")
                    continue
                result = self.robot.move_joints(HOME_JOINTS)
                if result.startswith("ERROR"):
                    self.get_logger().error(f"이동 실패: {result}")
                else:
                    self.get_logger().info("홈/탑다운 자세로 이동 완료.")
            elif key in (ord('o'), ord('O')):
                # 로봇 동작과 무관 - 실험 로깅용 메타데이터만 입력받음(P0/P1).
                oid = input(f"object_id (XYZ-IBD, 현재='{self.scene_object_id}', Enter=유지): ").strip()
                if oid:
                    self.scene_object_id = oid
                sid = input(f"scene_id (현재='{self.scene_id}', Enter=유지): ").strip()
                if sid:
                    self.scene_id = sid
                self.get_logger().info(
                    f"[실험 메타] object_id='{self.scene_object_id}' scene_id='{self.scene_id}'")
            elif key in (ord('w'), ord('W')):
                self.capture_fixed_view_waypoint()
            elif key in (ord('f'), ord('F')):
                if self.intrinsics is None or self.depth_image is None or self.color_image is None:
                    self.get_logger().warn("카메라 데이터가 아직 준비되지 않았습니다.")
                    continue
                if not all(n in self.fixed_view_joints for n in FIXED_VIEW_NAMES):
                    missing = [n for n in FIXED_VIEW_NAMES if n not in self.fixed_view_joints]
                    self.get_logger().warn(f"고정 웨이포인트 미완성(부족: {missing}) - W키로 먼저 5개를 저장하세요.")
                    continue
                self.get_logger().info(
                    "고정시점 다중시점 캡처 시작 (로봇이 여러 번 움직입니다 - 주변 확인!)...")
                self.capture_fixed_views_and_run_inference()


def main(args=None):
    rclpy.init(args=args)
    node = GraspNetLiveNode()
    try:
        node.spin_loop()
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
