#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TCP(Tool Center Point)를 새로 설정한 뒤, saved_poses.json에 저장된 기존 자세들의
cartesian(X,Y,Z,Rz,Ry,Rx) 값을 새 TCP 기준으로 다시 조회해서 갱신합니다.

원리:
  - joints(조인트 각도)는 TCP 설정과 무관하게 그대로 유효하므로 재사용합니다.
  - 각 자세의 joints로 로봇을 실제로 이동시킨 뒤, GETPOS로 새로운 cartesian 값을
    다시 조회하여 덮어씁니다.
  - saved_at도 갱신 시각으로 함께 업데이트합니다.

주의:
  - 이 스크립트는 저장된 모든 자세로 로봇을 실제로 순서대로 이동시킵니다.
  - 실행 전 settool_gripper.py로 TCP가 이미 정상 등록되어 있는지 확인하세요.
  - 로봇 주변 안전을 확인하고, 체스보드나 장애물 배치를 다시 한번 점검하세요.
  - 갱신 전 원본 파일은 자동으로 백업됩니다 (saved_poses.json.bak_<타임스탬프>).

실행: python3 refresh_cartesian_after_tcp.py
"""

import sys
import os
import json
import time
import shutil
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zeus_client import ZeusRobotClient

POSES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_poses.json")
SETTLE_TIME_SEC = 1.0


def load_poses():
    if not os.path.exists(POSES_FILE):
        print(f"[오류] {POSES_FILE} 이 없습니다.")
        sys.exit(1)
    with open(POSES_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_poses(poses):
    with open(POSES_FILE, "w", encoding="utf-8") as f:
        json.dump(poses, f, ensure_ascii=False, indent=2)


def backup_file():
    if os.path.exists(POSES_FILE):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = f"{POSES_FILE}.bak_{ts}"
        shutil.copy2(POSES_FILE, backup_path)
        print(f"[백업] 원본을 {backup_path} 로 백업했습니다.")


def main():
    poses = load_poses()
    print(f"[정보] {len(poses)}개 저장된 자세를 발견했습니다: {list(poses.keys())}")

    valid_entries = {name: entry for name, entry in poses.items() if entry.get("joints")}
    skipped = set(poses) - set(valid_entries)
    if skipped:
        print(f"[안내] joints 값이 없어 건너뛸 자세: {sorted(skipped)}")

    if not valid_entries:
        print("[오류] joints 값을 가진 자세가 하나도 없습니다.")
        return

    backup_file()

    print("\n[안내] 이 스크립트는 저장된 모든 자세로 로봇을 순서대로 이동시킵니다.")
    print("       (조인트 각도는 그대로 재사용, TCP 기준 직교좌표만 새로 조회합니다)")
    confirm = input("로봇 주변 안전을 확인했다면 y를 입력하세요 (다른 키는 취소): ").strip().lower()
    if confirm != 'y':
        print("[취소] 아무 것도 하지 않았습니다.")
        return

    print("[정보] 로봇 서버에 연결 중...")
    robot = ZeusRobotClient()

    updated_count = 0
    failed = []

    try:
        for idx, (name, entry) in enumerate(valid_entries.items()):
            joints = entry["joints"]
            print(f"\n--- [{idx+1}/{len(valid_entries)}] '{name}' -> {joints} ---")

            result = robot.move_joints(joints)
            if result.startswith("ERROR"):
                print(f"[건너뜀] 이동 실패: {result}")
                failed.append(name)
                continue

            time.sleep(SETTLE_TIME_SEC)

            try:
                pose = robot.get_pose()
            except Exception as e:
                print(f"[건너뜀] 자세 조회 실패: {e}")
                failed.append(name)
                continue

            if pose["cartesian"] is None:
                print("[건너뜀] cartesian 값을 얻지 못했습니다.")
                failed.append(name)
                continue

            old_cartesian = entry.get("cartesian")
            poses[name]["cartesian"] = pose["cartesian"]
            poses[name]["joints"] = pose["joints"] if pose["joints"] else joints  # 실측값으로 재확인
            poses[name]["saved_at"] = datetime.now().isoformat(timespec="seconds")
            poses[name]["tcp_refreshed"] = True

            print(f"[갱신] '{name}'")
            print(f"       이전 cartesian: {old_cartesian}")
            print(f"       새 cartesian:   {pose['cartesian']}")
            updated_count += 1

        save_poses(poses)
        print(f"\n[완료] {updated_count}/{len(valid_entries)}개 자세를 갱신했습니다.")
        if failed:
            print(f"[안내] 갱신 실패한 자세: {failed}")
            print("       필요하면 zeus_keyboard_teleop.py로 개별적으로 다시 잡아주세요.")
        print(f"[완료] 저장 위치: {POSES_FILE}")

    finally:
        robot.close()
        print("\n[정리] 로봇 연결을 종료했습니다.")


if __name__ == "__main__":
    main()
