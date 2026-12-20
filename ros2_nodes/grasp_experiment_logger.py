#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P0/P1 작업: GraspNet 시스템의 실제 동작을 정량적으로 기록하는 로거.

새 알고리즘이 아니라 "기존 파이프라인이 이미 계산하는 값을 파일로 남기는" 역할만 함.
ROS2/torch/GraspNet import 없음 - 단독으로 import해서 테스트 가능.

두 개의 CSV로 나눔(한 CSV에 전부 넣고 행을 나중에 고쳐 쓰는 방식은 깨지기 쉬워서 피함):
  results.csv    : grasp 후보 하나당 한 행. 검증 단계(폭/기울기/clearance/IK)까지의 결과.
                   DRY-RUN(로봇 미연결)에서도 전부 채워짐 - 로봇을 움직이지 않음.
  executions.csv : 사람이 실제로 실행을 선택한 grasp 1건당 한 행. PICKPLACE 결과 + 사람이
                   답한 grasp_success. (experiment_id, scene_id, view_id, grasp_id)로 results.csv와 조인 가능.

metadata.json: 실험 1회(experiment_id 1개) 시작 시각 등 최소 정보.

주의:
- clearance는 숫자 여유값이 아니라 gripper_clearance()가 실제로 반환하는 (통과 여부, 사유)뿐임.
  코드에 없는 수치를 지어내지 않고 "ok" 또는 실패 사유 문자열을 그대로 남김.
- ik_result는 폭/기울기/clearance를 통과한 후보만 값이 있고, 그 전에 탈락한 후보는
  "not_checked"로 남김(실제로 IK를 물어보지 않았다는 사실 자체가 데이터임).
- object_id/scene_id/experiment_id는 자동 인식하지 않음 - 호출부(사람)가 넘겨준 값을 그대로 씀.
"""
import csv
import json
import os
import time


RESULT_FIELDS = [
    "experiment_id", "timestamp", "object_id", "scene_id", "view_id", "grasp_id",
    "object_cluster_id",  # object_id와 별개: 장면 내 물체 덩어리 번호(assign_points_to_objects), -1=소속 없음
    "grasp_score", "measured_grasp_width_mm", "clearance_ok", "clearance_reason",
    "approach_angle_deg", "ik_result", "verification_result", "failure_reason",
    "processing_time_s",
]

EXECUTION_FIELDS = [
    "experiment_id", "timestamp", "object_id", "scene_id", "view_id", "grasp_id",
    "execution_result", "grasp_success", "failure_reason",
]


class ExperimentLogger:
    def __init__(self, base_dir=None, experiment_id=None):
        self.base_dir = base_dir or os.path.expanduser("~/zeus/experiments")
        self.experiment_id = experiment_id or time.strftime("%Y%m%d_%H%M%S")
        self.exp_dir = os.path.join(self.base_dir, self.experiment_id)
        self._results_path = os.path.join(self.exp_dir, "results.csv")
        self._executions_path = os.path.join(self.exp_dir, "executions.csv")
        self._meta_path = os.path.join(self.exp_dir, "metadata.json")
        try:
            os.makedirs(self.exp_dir, exist_ok=True)
            if not os.path.exists(self._meta_path):
                with open(self._meta_path, "w") as f:
                    json.dump({"experiment_id": self.experiment_id,
                              "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
        except Exception as e:
            print(f"[실험 로거] 초기화 실패({e}) - 이후 기록은 조용히 건너뜀")
            self.exp_dir = None

    def _append_row(self, path, fields, row):
        """row에 없는 필드는 빈 칸으로. fields에 없는 키가 row에 있으면 조용히 무시(스키마 밖 실수 방지 위해 예외 발생)."""
        if self.exp_dir is None:
            return
        unknown = set(row) - set(fields)
        if unknown:
            raise ValueError(f"CSV 스키마에 없는 필드: {unknown}")
        is_new = not os.path.exists(path)
        try:
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if is_new:
                    w.writeheader()
                w.writerow({k: row.get(k, "") for k in fields})
        except Exception as e:
            print(f"[실험 로거] 기록 실패({e}) - 이 행은 유실됨: {row.get('grasp_id', '?')}")

    def log_candidate(self, **kwargs):
        """grasp 후보 하나의 검증 결과 한 행. 필수: experiment_id는 자동 채움.
        나머지는 kwargs로: object_id, scene_id, view_id, grasp_id, object_cluster_id,
        grasp_score, measured_grasp_width_mm, clearance_ok, clearance_reason,
        approach_angle_deg, ik_result, verification_result, failure_reason, processing_time_s."""
        row = dict(kwargs)
        row["experiment_id"] = self.experiment_id
        row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._append_row(self._results_path, RESULT_FIELDS, row)

    def log_execution(self, **kwargs):
        """실제 실행된 grasp 1건의 결과. 필수 kwargs: object_id, scene_id, view_id, grasp_id,
        execution_result, grasp_success, failure_reason."""
        row = dict(kwargs)
        row["experiment_id"] = self.experiment_id
        row["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._append_row(self._executions_path, EXECUTION_FIELDS, row)
