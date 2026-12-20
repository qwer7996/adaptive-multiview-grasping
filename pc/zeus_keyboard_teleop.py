#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
우분투에서 키보드로 Zeus 로봇 조인트를 조그(jog)하는 스크립트.
다른 파일(zeus_client.py 등)을 import하지 않는 완전 독립 실행형입니다.
(통신에 필요한 소켓 코드를 전부 이 파일 안에 포함시켰습니다.)

[업그레이드 사항]
  - 현재 자세(조인트 각도 + 가능하면 직교좌표)를 이름 붙여 로컬 JSON 파일에 저장
  - 저장된 자세 목록 조회
  - 저장된 자세로 실제 복귀(MOVEJ, 절대 조인트 이동)
  - 서버에 GETPOS / MOVEJ 명령이 추가되어 있어야 동작합니다.
    (tcp_server_zeus.py에 두 명령을 추가하는 패치를 별도로 적용해주세요.)

조작법:
  1~6      : 움직일 조인트 선택 (시작 시 기본값 J1)
  + 또는 = : 선택된 조인트를 현재 스텝만큼 + 방향 회전
  -        : 선택된 조인트를 현재 스텝만큼 - 방향 회전
  [        : 스텝 크기 절반으로 줄이기 (최소 0.5도)
  ]        : 스텝 크기 두 배로 늘리기 (최대 20도)
  p        : 현재 자세 조회해서 화면에 출력 (저장은 안 함)
  s        : 현재 자세를 이름 붙여 저장 (예: top_down, front_view 등)
  l        : 저장된 자세 목록 보기
  g        : 저장된 자세 이름을 입력받아 그 자세로 복귀 (MOVEJ, 절대 이동)
  q        : 종료

주의:
  - 한 번 움직임이 끝날 때까지(서버로부터 DONE 응답) 다음 키 입력을 처리하므로,
    조이스틱처럼 완전히 매끄럽게 연속으로 움직이지는 않고 "누를 때마다 한 스텝씩" 움직입니다.
  - 'g'로 저장된 자세에 복귀할 때는 절대좌표로 순간 이동하듯 명령이 들어갑니다.
    작업대 위에 물체나 장애물 배치가 바뀌었다면 충돌 위험이 있으니,
    처음에는 로봇 컨트롤러 쪽 MotionParam 속도를 낮춰서 테스트하세요.
  - 실행 전 로봇 주변에 사람/장애물이 없는지, 비상정지 버튼 위치를 확인하세요.
  - 실행 전 컨트롤러 쪽에서 tcp_server_zeus.py가 먼저 떠 있어야 합니다.

실행: python3 zeus_keyboard_teleop.py
"""

import socket
import sys
import os
import json
import termios
import tty
import select
from datetime import datetime

HOST = "192.168.0.23"   # 제우스 컨트롤러 IP - 필요시 수정
PORT = 9999              # tcp_server_zeus.py의 PORT와 반드시 동일해야 함
TIMEOUT = 30

DEFAULT_STEP = 2.0   # degree
MIN_STEP = 0.5
MAX_STEP = 20.0

# 저장된 자세를 보관할 파일 (이 스크립트와 같은 폴더에 생성됩니다)
POSES_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "saved_poses.json")


# ------------------------------------------------------
# 통신 부분 (이 파일 안에서만 쓰는 최소한의 소켓 코드)
# ------------------------------------------------------
def connect(host=HOST, port=PORT, timeout=TIMEOUT):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    sock.connect((host, port))
    try:
        welcome = recv_line(sock)
        print(f"[서버] {welcome}")
    except socket.timeout:
        pass
    return sock


def recv_line(sock):
    data = sock.recv(1024)
    if not data:
        raise ConnectionError("서버가 연결을 종료했습니다.")
    return data.decode('utf-8').strip()


def send_and_wait(sock, payload):
    """명령을 보내고 DONE/ERROR/UNKNOWN_CMD/POS: 까지 대기 후 마지막 응답을 반환."""
    sock.send(payload.encode('utf-8'))
    while True:
        reply = recv_line(sock)
        print(f"[서버] {reply}")
        if (reply == "DONE" or reply.startswith("ERROR")
                or reply == "UNKNOWN_CMD" or reply.startswith("POS:")):
            return reply


def send_jog(sock, joint_index, delta_deg):
    """지정한 조인트(1~6) 하나만 현재 위치 기준 delta_deg만큼 상대 회전."""
    return send_and_wait(sock, f"JOG:{joint_index},{delta_deg}")


def get_pose(sock):
    """
    서버에 GETPOS 명령을 보내 현재 자세를 조회.
    반환: {"joints": [j1..j6] 또는 None, "cartesian": [x,y,z,rz,ry,rx] 또는 None}
    서버가 GETPOS를 아직 지원하지 않으면 예외를 던집니다.
    """
    reply = send_and_wait(sock, "GETPOS")
    if not reply.startswith("POS:"):
        raise RuntimeError(f"위치 조회 실패 또는 서버 미지원: {reply}")

    body = reply[len("POS:"):]
    jnt_part, _, pos_part = body.partition("|")

    def parse_floats(s):
        try:
            return [float(v) for v in s.split(",")]
        except ValueError:
            return None  # "NA,NA,..." 이거나 파싱 불가

    return {"joints": parse_floats(jnt_part), "cartesian": parse_floats(pos_part)}


def move_to_joints(sock, joints):
    """저장된 조인트 각도 리스트([j1..j6])로 절대 이동 (MOVEJ). 서버 지원 필요."""
    coords = ",".join(str(v) for v in joints)
    return send_and_wait(sock, "MOVEJ:" + coords)


# ------------------------------------------------------
# 자세 저장/불러오기 (로컬 JSON 파일)
# ------------------------------------------------------
def load_poses():
    if not os.path.exists(POSES_FILE):
        return {}
    try:
        with open(POSES_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        print(f"[경고] {POSES_FILE} 파일을 읽는 데 실패했습니다. 빈 목록으로 시작합니다.")
        return {}


def save_poses(poses):
    with open(POSES_FILE, "w", encoding="utf-8") as f:
        json.dump(poses, f, ensure_ascii=False, indent=2)


def print_pose_dict(pose_entry):
    joints = pose_entry.get("joints")
    cartesian = pose_entry.get("cartesian")
    if joints:
        joint_str = ", ".join(f"J{i+1}={v:.2f}" for i, v in enumerate(joints))
        print(f"    조인트: {joint_str}")
    else:
        print("    조인트: (조회 실패 또는 서버 미지원)")

    if cartesian:
        labels = ["X", "Y", "Z", "Rz", "Ry", "Rx"]
        pos_str = ", ".join(f"{l}={v:.2f}" for l, v in zip(labels, cartesian))
        print(f"    직교좌표: {pos_str}")
    else:
        print("    직교좌표: (조회 실패 또는 서버 미지원)")


# ------------------------------------------------------
# 터미널 입력을 잠깐 정상 모드로 되돌려 문자열 입력을 받는 헬퍼
# (raw 모드인 채로는 input()이 줄바꿈 처리를 못 해서 이름 입력이 어렵습니다)
# ------------------------------------------------------
def read_line_normally(prompt):
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)  # 혹시 raw면 정리
        tty.setcbreak(fd)  # 최소한의 정상 입력 흐름 보장
        termios.tcsetattr(fd, termios.TCSANOW, termios.tcgetattr(fd))
        # 완전한 cooked 모드로 전환해서 input() 사용
        cooked = termios.tcgetattr(fd)
        cooked[3] = cooked[3] | termios.ICANON | termios.ECHO
        termios.tcsetattr(fd, termios.TCSANOW, cooked)
        return input(prompt)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


# ------------------------------------------------------
# 키보드 입력 부분
# ------------------------------------------------------
def get_key(timeout=0.1):
    """터미널을 raw 모드로 바꿔 Enter 없이 한 글자만 읽어옴. 입력 없으면 빈 문자열 반환."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        rlist, _, _ = select.select([sys.stdin], [], [], timeout)
        if rlist:
            return sys.stdin.read(1)
        return ''
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def main():
    active_joint = 1
    step = DEFAULT_STEP

    print(__doc__)

    try:
        sock = connect()
    except ConnectionRefusedError:
        print(f"연결 실패: {HOST}:{PORT}에 접속할 수 없습니다. "
              f"컨트롤러에서 tcp_server_zeus.py가 실행 중인지 확인하세요.")
        sys.exit(1)

    try:
        print(f"[준비 완료] 선택된 조인트: J{active_joint}, 스텝: {step}도")
        while True:
            key = get_key()

            if key == '':
                continue

            elif key == 'q':
                print("\n종료합니다.")
                break

            elif key in '123456':
                active_joint = int(key)
                print(f"[선택] J{active_joint} (스텝 {step}도)")

            elif key in ('+', '='):
                send_jog(sock, active_joint, step)

            elif key == '-':
                send_jog(sock, active_joint, -step)

            elif key == '[':
                step = max(MIN_STEP, step / 2)
                print(f"[스텝 변경] {step}도")

            elif key == ']':
                step = min(MAX_STEP, step * 2)
                print(f"[스텝 변경] {step}도")

            elif key == 'p':
                # 조회만, 저장은 안 함
                try:
                    pose = get_pose(sock)
                    print("[현재 자세]")
                    print_pose_dict(pose)
                except Exception as e:
                    print(f"[오류] 자세 조회 실패: {e}")
                    print("       서버에 GETPOS 명령이 추가되어 있는지 확인하세요.")

            elif key == 's':
                try:
                    pose = get_pose(sock)
                except Exception as e:
                    print(f"[오류] 자세 조회 실패: {e}")
                    print("       서버에 GETPOS 명령이 추가되어 있는지 확인하세요.")
                    continue

                name = read_line_normally("\n저장할 자세 이름을 입력하세요 (예: top_down): ").strip()
                if not name:
                    print("[취소] 이름이 비어 있어 저장하지 않았습니다.")
                    continue

                poses = load_poses()
                if name in poses:
                    overwrite = read_line_normally(
                        f"'{name}'는 이미 존재합니다. 덮어쓸까요? (y/N): "
                    ).strip().lower()
                    if overwrite != 'y':
                        print("[취소] 저장하지 않았습니다.")
                        continue

                poses[name] = {
                    "joints": pose["joints"],
                    "cartesian": pose["cartesian"],
                    "saved_at": datetime.now().isoformat(timespec="seconds"),
                }
                save_poses(poses)
                print(f"[저장 완료] '{name}' -> {POSES_FILE}")
                print_pose_dict(pose)

            elif key == 'l':
                poses = load_poses()
                if not poses:
                    print("[저장된 자세 없음]")
                else:
                    print(f"[저장된 자세 목록] (총 {len(poses)}개)")
                    for name, entry in poses.items():
                        saved_at = entry.get("saved_at", "알 수 없음")
                        print(f"  - {name}  (저장 시각: {saved_at})")
                        print_pose_dict(entry)

            elif key == 'g':
                poses = load_poses()
                if not poses:
                    print("[저장된 자세 없음] 먼저 's'로 자세를 저장하세요.")
                    continue

                print("[저장된 자세 목록]", ", ".join(poses.keys()))
                name = read_line_normally("복귀할 자세 이름을 입력하세요: ").strip()
                if name not in poses:
                    print(f"[오류] '{name}' 이라는 이름의 자세가 없습니다.")
                    continue

                joints = poses[name].get("joints")
                if not joints:
                    print(f"[오류] '{name}'에는 조인트 각도가 저장되어 있지 않아 복귀할 수 없습니다.")
                    continue

                confirm = read_line_normally(
                    f"'{name}' 자세(조인트 {joints})로 이동합니다. 주변 안전 확인 후 계속할까요? (y/N): "
                ).strip().lower()
                if confirm != 'y':
                    print("[취소] 이동하지 않았습니다.")
                    continue

                try:
                    result = move_to_joints(sock, joints)
                    if result.startswith("ERROR"):
                        print(f"[이동 실패] {result}")
                    else:
                        print(f"[이동 완료] '{name}' 자세로 복귀했습니다.")
                except Exception as e:
                    print(f"[오류] 이동 중 예외 발생: {e}")

            else:
                pass  # 정의되지 않은 키는 무시
    finally:
        sock.close()


if __name__ == "__main__":
    main()
