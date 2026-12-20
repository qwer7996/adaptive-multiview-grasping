#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS2 노드: RGB 화면에서 물체를 클릭 -> (1단계, 대략) SAM2 마스크+depth로 대략적인
grasp 지점 계산 -> 그 지점 바로 위로 카메라를 재배치(hover) -> (2단계, 정밀) 그
자리에서 다시 SAM2+depth로 정밀 재계산 -> camera_base_transform.py로 로봇 베이스
좌표 변환 -> Pick & Place.

2단계로 나누는 이유: 물체가 화면 가장자리/비스듬한 각도로 찍히면 원근 왜곡 때문에
중심이 실제 물체 중심과 어긋남. 대략적인 위치로 먼저 카메라를 재배치해서 물체를
화면 중앙(카메라 광축에 가깝게) 오도록 만든 뒤 다시 재보면 이 왜곡이 크게 줄어듦.

전제:
  - realsense2_camera 노드가 실행 중이고 아래 세 토픽이 발행되고 있어야 함:
      /camera/camera/color/image_raw
      /camera/camera/aligned_depth_to_color/image_raw
      /camera/camera/color/camera_info
  - tcp_server_zeus.py가 Tool1(TCP, 146mm) 활성 상태로 떠 있어야 함
    (ChArUco 캘리브레이션 조건과 동일해야 camera_base_transform.py 결과가 맞음)
  - camera_base_transform.py, zeus_client.py가 같은 폴더 또는 PYTHONPATH에 있어야 함

사용:
  1. 실행하면 "click object to grasp" 창이 뜸
  2. 집고 싶은 물체를 마우스로 클릭 (대략적인 위치면 충분함)
  3. 로봇이 자동으로 그 지점 바로 위로 이동 (hover)
  4. 그 자리에서 다시 자동으로 정밀 재계산 -> mask_result 창 + 계획 확인 프롬프트
  5. y 입력 시 Pick & Place 실행. ESC로 다음 클릭 대기 중 종료.

실행: python3 grasp_target_node.py
"""

import sys
import os

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

import numpy as np
import cv2
import open3d as o3d
import torch

from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_base_transform import CameraBaseTransform
from zeus_client import ZeusRobotClient

# ============================================================
# 설정값 - 실제 경로/파일명으로 수정
# ============================================================
SAM2_CHECKPOINT = "/home/rces/sam2/checkpoints/sam2.1_hiera_large.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"
HANDEYE_JSON = "/home/rces/zeus/calibration_data_charuco/handeye_result_zyx.json"

MIN_MASK_DEPTH_POINTS = 30       # 마스크 안 유효 depth 포인트 최소 개수
PLANE_DIST_THRESHOLD_M = 0.008   # RANSAC 평면 제거 거리 임계값 (m)
VOXEL_SIZE_M = 0.003             # 다운샘플링 voxel 크기 (m)
GRIPPER_MAX_OPENING_MM = 45.0    # 실측 그리퍼 모델링(3D 프린트 손가락) 개폭 한계 - 실제 약 47mm, 안전마진 둠

FRAME_SETTLE_SPINS = 10          # hover 이동 후 새 프레임 받을 때까지 스핀 횟수

# --- Pick & Place 설정 ---
# 주의: 이 orientation은 원래 run_pick_and_place의 p_pick 근처 값을 그대로 가져온
# 것으로, 지금 카메라로 보는 물체 위치(workspace 반대편 구역)에서도 IK가 그대로
# 풀린다는 보장이 없음. 처음 실행할 땐 그리퍼를 닫기 전 단계(approach/open)까지만
# 눈으로 확인하고 진행할 것.
GRASP_RZ = -1.31
GRASP_RY = 0.05
GRASP_RX = 179.95
PLACE_DX_MM = 45.0   # +X 방향으로 45mm 옆에 place
PLACE_DY_MM = 0.0
LIFT_HEIGHT_MM = 80.0  # 접근/후퇴 높이

# 경험적 XY 보정 테스트 결과: 14mm 보정을 넣으니 반대쪽으로 어긋남 -> 제거.
# 즉 고정된 방향성 편향(그리퍼 오프셋)이 아니라 캡처마다 달라지는 잔차성 오차였음
# (ChArUco 표준편차 1.58mm, 최대 8.2mm 범위 안에서 방향이 바뀔 수 있음).
GRASP_CORRECTION_CAM_X_MM = 1.58

# 경험적 Z 보정: 검증 안 된 상수를 상황과 무관하게 적용했다가 테이블을 뚫고
# 내려가는 사고가 났었음 - 여러 높이에서 재검증하기 전까진 0으로 둘 것.
GRASP_CORRECTION_BASE_Z_MM = 0.0

# 안전장치: 로봇 베이스 좌표계 기준, 테이블 표면보다 명백히 낮은 Z는 절대 명령하지 않음.
# 반드시 실측해서 채울 것 (그리퍼를 저속 jog로 테이블에 닿기 직전까지 내려서 그때
# GETPOS 값을 읽고 여유 몇 mm를 뺀 값). None이면 pick 실행 자체를 막음.
TABLE_SAFE_MIN_Z_MM = None

# Pick & Place 끝나면(성공/실패 무관) 복귀할 관측 자세 - 사용자 지정 홈 자세
HOME_JOINTS = [0.10, 0.29, -89.98, -180.63, 74.64, 89.74]


class GraspDetection:
    """한 번의 SAM2+depth 계산 결과를 담는 컨테이너."""
    def __init__(self, grasp_cam_mm, grasp_rz, short_side_mm, blended_image):
        self.grasp_cam_mm = grasp_cam_mm
        self.grasp_rz = grasp_rz
        self.short_side_mm = short_side_mm
        self.blended_image = blended_image


class GraspTargetNode(Node):
    def __init__(self):
        super().__init__('grasp_target_node')
        self.bridge = CvBridge()
        self.color_image = None
        self.depth_image = None
        self.intrinsics = None
        self.clicked_point = None

        self.create_subscription(Image, '/camera/camera/color/image_raw', self.color_cb, 10)
        self.create_subscription(Image, '/camera/camera/aligned_depth_to_color/image_raw', self.depth_cb, 10)
        self.create_subscription(CameraInfo, '/camera/camera/color/camera_info', self.info_cb, 10)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.get_logger().info("SAM2 모델 로드 중 (device=%s)..." % device)
        sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT, device=device)
        self.predictor = SAM2ImagePredictor(sam2_model)

        self.cam_base = CameraBaseTransform(HANDEYE_JSON)
        self.robot = ZeusRobotClient()

        cv2.namedWindow("click object to grasp")
        cv2.setMouseCallback("click object to grasp", self._on_mouse)

        self.get_logger().info("준비 완료. 이미지 창에서 집을 물체를 클릭하세요. (ESC로 종료)")

    def color_cb(self, msg):
        self.color_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def depth_cb(self, msg):
        # RealSense aligned depth는 기본적으로 16UC1, 단위 mm
        self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='16UC1')

    def info_cb(self, msg):
        self.intrinsics = {
            "fx": msg.k[0], "fy": msg.k[4],
            "cx": msg.k[2], "cy": msg.k[5],
        }

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicked_point = (x, y)

    def _deproject(self, u, v, depth_mm):
        """픽셀(u,v) + depth(mm) -> 카메라 좌표계 3D 점 (m 단위, +X right/+Y down/+Z forward)."""
        fx, fy, cx, cy = (self.intrinsics["fx"], self.intrinsics["fy"],
                          self.intrinsics["cx"], self.intrinsics["cy"])
        z = depth_mm / 1000.0
        x = (u - cx) * z / fx
        y = (v - cy) * z / fy
        return x, y, z

    def wait_for_click(self):
        """다음 클릭이 들어올 때까지 스핀하면서 화면 갱신. ESC 누르면 None 반환."""
        self.clicked_point = None
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.01)
            if self.color_image is not None:
                cv2.imshow("click object to grasp", self.color_image)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                return None
            if self.clicked_point is not None:
                return self.clicked_point
        return None

    def _spin_for_fresh_frame(self, n=FRAME_SETTLE_SPINS):
        """이동 직후 새 프레임이 들어올 때까지 몇 번 스핀."""
        for _ in range(n):
            rclpy.spin_once(self, timeout_sec=0.1)

    def _detect_grasp_at(self, u, v, show_window):
        """
        (u,v) 지점을 SAM2 프롬프트로 사용해 grasp 지점을 계산.
        성공 시 GraspDetection, 실패 시 None.
        """
        if self.intrinsics is None or self.depth_image is None or self.color_image is None:
            self.get_logger().warn("카메라 데이터가 아직 준비되지 않았습니다.")
            return None

        # 1) SAM2로 마스크 추출
        rgb = cv2.cvtColor(self.color_image, cv2.COLOR_BGR2RGB)
        self.predictor.set_image(rgb)
        masks, scores, _ = self.predictor.predict(
            point_coords=np.array([[u, v]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        best_mask = masks[int(np.argmax(scores))].astype(bool)

        # 2) 마스크 안 픽셀들을 depth로 3D화 (카메라 원본 좌표계, m 단위)
        ys, xs = np.where(best_mask)
        depths_mm = self.depth_image[ys, xs].astype(np.float32)
        valid = depths_mm > 0
        xs, ys, depths_mm = xs[valid], ys[valid], depths_mm[valid]

        if len(depths_mm) < MIN_MASK_DEPTH_POINTS:
            self.get_logger().warn(
                "마스크 안 유효 depth 포인트가 너무 적습니다 (%d개, 최소 %d개 필요)."
                % (len(depths_mm), MIN_MASK_DEPTH_POINTS))
            return None

        pts = np.array([self._deproject(uu, vv, dd) for uu, vv, dd in zip(xs, ys, depths_mm)])

        # 3) 평면 제거 (마스크 경계에 섞인 배경/테이블 노이즈 정리)
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE_M)

        if len(pcd.points) > 50:
            try:
                _, inliers = pcd.segment_plane(
                    distance_threshold=PLANE_DIST_THRESHOLD_M, ransac_n=3, num_iterations=500)
                pcd = pcd.select_by_index(inliers, invert=True)
            except Exception:
                pass

        if len(pcd.points) < 10:
            self.get_logger().warn("평면 제거 후 남은 포인트가 너무 적습니다 - 이 물체는 건너뜁니다.")
            return None

        pts_clean = np.asarray(pcd.points)

        # 4) grasp 지점: 3D 포인트 전체의 중심(centroid) - 물체가 세워져 있든
        #    비스듬히 누워있든 한쪽으로 안 쏠리게 계산
        mean_pt = pts_clean.mean(axis=0)
        grip_x, grip_y = float(mean_pt[0]), float(mean_pt[1])

        radius_m = (GRIPPER_MAX_OPENING_MM / 1000.0) / 2.0
        dist_xy = np.linalg.norm(pts_clean[:, :2] - np.array([grip_x, grip_y]), axis=1)
        nearby = pts_clean[dist_xy < radius_m]
        if len(nearby) < 5:
            nearby = pts_clean
        grip_z = float(nearby[:, 2].min())

        grasp_cam_m = np.array([grip_x, grip_y, grip_z])
        grasp_cam_mm = grasp_cam_m * 1000.0
        grasp_cam_mm[0] += GRASP_CORRECTION_CAM_X_MM

        # 4-1) 그립 축(닫히는 방향) = 3D 주축(PCA)에 수직인 방향
        cov = np.cov((pts_clean - mean_pt).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        principal_axis = eigvecs[:, int(np.argmax(eigvals))]
        axis_xy_angle_deg = np.degrees(np.arctan2(principal_axis[1], principal_axis[0]))
        grip_axis_deg = axis_xy_angle_deg + 90.0
        grip_axis_deg = ((grip_axis_deg + 90.0) % 180.0) - 90.0
        grasp_rz = GRASP_RZ + grip_axis_deg

        perp_dir = np.array([np.cos(np.radians(grip_axis_deg)), np.sin(np.radians(grip_axis_deg))])
        proj = pts_clean[:, :2] @ perp_dir
        short_side_mm = float((proj.max() - proj.min()) * 1000.0)
        if short_side_mm > GRIPPER_MAX_OPENING_MM:
            self.get_logger().warn(
                "물체의 그립 방향 폭(%.1fmm)이 그리퍼 최대 개폭(%.1fmm)보다 큽니다 - "
                "이 방향으로도 파지가 불가능할 수 있습니다." % (short_side_mm, GRIPPER_MAX_OPENING_MM))

        blended = None
        if show_window:
            mask_u8 = (best_mask.astype(np.uint8)) * 255
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            overlay = self.color_image.copy()
            overlay[best_mask] = (0, 0, 255)
            blended = cv2.addWeighted(self.color_image, 0.6, overlay, 0.4, 0)
            cv2.drawContours(blended, contours, -1, (0, 255, 0), 2)
            bx, by, bw, bh = cv2.boundingRect(mask_u8)
            cv2.rectangle(blended, (bx, by), (bx + bw, by + bh), (255, 128, 0), 1)
            cv2.putText(blended, "SAM2 score=%.2f grip_axis=%.1f width=%.1fmm" %
                        (float(scores[int(np.argmax(scores))]), grip_axis_deg, short_side_mm),
                        (bx, max(0, by - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(blended, (u, v), 5, (0, 255, 0), -1)

            gpx = int(grip_x * self.intrinsics["fx"] / grip_z + self.intrinsics["cx"])
            gpy = int(grip_y * self.intrinsics["fy"] / grip_z + self.intrinsics["cy"])
            cv2.circle(blended, (gpx, gpy), 6, (255, 0, 255), -1)
            line_len = max(bw, bh) * 0.5
            theta = np.radians(grip_axis_deg)
            dx_line, dy_line = np.cos(theta) * line_len, np.sin(theta) * line_len
            p1 = (int(gpx - dx_line), int(gpy - dy_line))
            p2 = (int(gpx + dx_line), int(gpy + dy_line))
            cv2.line(blended, p1, p2, (0, 255, 255), 2)

        return GraspDetection(grasp_cam_mm, grasp_rz, short_side_mm, blended)

    def process_click(self, u, v):
        # ---- 1단계 (대략): 클릭 지점 기준으로 대략적인 grasp 지점 계산 ----
        coarse = self._detect_grasp_at(u, v, show_window=False)
        if coarse is None:
            return None

        pose_before = self.robot.get_pose()
        robot_pose_before = pose_before["cartesian"]
        coarse_base_mm = self.cam_base.camera_point_to_base(coarse.grasp_cam_mm, robot_pose_before)

        # ---- hover: 카메라를 그 지점 바로 위로 재배치 ----
        # orientation은 그대로 유지 (회전 안 바뀜)하고 X,Y만 옮기므로, 카메라 위치가
        # base 기준으로 이동해야 할 델타를 그대로 플랜지/TCP에도 적용하면 됨
        # (회전이 고정이면 카메라와 플랜지는 항상 같은 방향으로 같이 이동함).
        camera_pos_before = self.cam_base.get_T_base_camera(robot_pose_before)[:3, 3]
        delta_x = coarse_base_mm[0] - camera_pos_before[0]
        delta_y = coarse_base_mm[1] - camera_pos_before[1]

        x0, y0, z0, rz0, ry0, rx0 = robot_pose_before
        hover_x, hover_y = x0 + delta_x, y0 + delta_y

        self.get_logger().info(
            "대략 위치(베이스, mm): %s -> hover 이동: (%.2f, %.2f) -> (%.2f, %.2f)" %
            (np.round(coarse_base_mm, 1), x0, y0, hover_x, hover_y))

        move_result = self.robot.move(hover_x, hover_y, z0, rz0, ry0, rx0)
        if move_result.startswith("ERROR"):
            self.get_logger().error("hover 이동 실패: %s - 재감지를 건너뛰고 대략값으로 진행합니다." % move_result)
            self._confirm_and_pick_place(coarse_base_mm, coarse.grasp_rz)
            return coarse_base_mm

        # 새 카메라 자세에서 프레임이 갱신될 때까지 대기
        self._spin_for_fresh_frame()

        # ---- 2단계 (정밀): 화면 중앙 근처에서 다시 감지 ----
        pose_after = self.robot.get_pose()
        robot_pose_after = pose_after["cartesian"]
        h_img, w_img = self.color_image.shape[:2]
        fine = self._detect_grasp_at(w_img // 2, h_img // 2, show_window=True)

        if fine is None:
            self.get_logger().warn("정밀 재감지 실패 - 대략값으로 진행합니다.")
            self._confirm_and_pick_place(coarse_base_mm, coarse.grasp_rz)
            return coarse_base_mm

        grasp_base_mm = self.cam_base.camera_point_to_base(fine.grasp_cam_mm, robot_pose_after)
        grasp_base_mm[2] += GRASP_CORRECTION_BASE_Z_MM

        self.get_logger().info("Grasp 지점 (카메라 좌표계, mm): %s" % np.round(fine.grasp_cam_mm, 2))
        self.get_logger().info("Grasp 지점 (로봇 베이스, mm):   %s" % np.round(grasp_base_mm, 2))
        self.get_logger().info("그립 방향 폭 %.1fmm -> Rz=%.2f" % (fine.short_side_mm, fine.grasp_rz))

        h_img2, w_img2 = fine.blended_image.shape[:2]
        cv2.namedWindow("mask_result", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("mask_result", w_img2, h_img2)
        cv2.imshow("mask_result", fine.blended_image)
        print(">>> mask_result 창에서 확인 후 아무 키나 누르면 계속됩니다 <<<")
        cv2.waitKey(0)
        cv2.destroyWindow("mask_result")

        self._confirm_and_pick_place(grasp_base_mm, fine.grasp_rz)

        return grasp_base_mm

    def _confirm_and_pick_place(self, grasp_base_mm, grasp_rz):
        gx, gy, gz = grasp_base_mm
        px, py, pz = gx + PLACE_DX_MM, gy + PLACE_DY_MM, gz

        # 안전장치: 테이블 아래로 내려가는 명령은 절대 실행 안 함
        if TABLE_SAFE_MIN_Z_MM is None:
            self.get_logger().error(
                "TABLE_SAFE_MIN_Z_MM이 설정 안 됨 - 안전을 위해 pick 실행을 막습니다. "
                "테이블 표면 Z를 실측해서 코드 상단 상수를 채워주세요.")
            return
        if gz < TABLE_SAFE_MIN_Z_MM or pz < TABLE_SAFE_MIN_Z_MM:
            self.get_logger().error(
                "계산된 Z(%.2f 또는 %.2f)가 안전 최소값(%.2f)보다 낮습니다 - "
                "테이블 충돌 위험으로 실행을 막습니다." % (gz, pz, TABLE_SAFE_MIN_Z_MM))
            return

        print("\n=== Pick & Place 계획 ===")
        print("Grasp 지점 (베이스, mm): (%.2f, %.2f, %.2f)" % (gx, gy, gz))
        print("Place 지점 (베이스, mm): (%.2f, %.2f, %.2f)  [+X %.0fmm]" % (px, py, pz, PLACE_DX_MM))
        print("Orientation: Rz=%.2f (물체 회전 반영) Ry=%.2f Rx=%.2f (이 위치에서 미검증)" %
              (grasp_rz, GRASP_RY, GRASP_RX))
        print("접근/후퇴 높이: +%.0fmm" % LIFT_HEIGHT_MM)
        answer = input("이 계획대로 실행할까요? (y = 실행 / n = 취소): ").strip().lower()

        if answer != "y":
            self.get_logger().info("Pick & Place 취소됨.")
            return

        self.get_logger().info("PICKPLACE 명령 전송...")
        result = self.robot.pick_and_place(
            gx, gy, gz, grasp_rz, GRASP_RY, GRASP_RX,
            dx=PLACE_DX_MM, dy=PLACE_DY_MM, lift=LIFT_HEIGHT_MM
        )

        if result.startswith("ERROR"):
            self.get_logger().error("PICKPLACE 실패: %s" % result)
        else:
            self.get_logger().info("PICKPLACE 완료.")

        self.get_logger().info("관측 자세(top_down)로 복귀 중...")
        home_result = self.robot.move_joints(HOME_JOINTS)
        if home_result.startswith("ERROR"):
            self.get_logger().error("복귀 실패: %s (수동으로 top_down 자세로 옮겨주세요)" % home_result)
        else:
            self.get_logger().info("복귀 완료. 다음 물체를 클릭하세요.")


def main(args=None):
    rclpy.init(args=args)
    node = GraspTargetNode()
    try:
        while rclpy.ok():
            click = node.wait_for_click()
            if click is None:
                break
            node.process_click(*click)
    except KeyboardInterrupt:
        pass
    finally:
        node.robot.close()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
