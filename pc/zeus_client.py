#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Ubuntu 개발 PC용 Zeus 로봇 TCP 클라이언트
# 컨트롤러 쪽 tcp_server_zeus.py(Python 2.7, BusyBox, PuTTY로 실행)와 짝을 이룹니다.
#
# 사용법 1) 커맨드라인에서 좌표 한 번 던지고 끝내기 (자세 잡기용)
#   python3 zeus_client.py move 300 300 300 0 0 180
#   python3 zeus_client.py start
#
# 사용법 2) 다른 스크립트(카메라 캡처, GraspNet 파이프라인 등)에서 import
#   from zeus_client import ZeusRobotClient
#   with ZeusRobotClient() as robot:
#       robot.move(300, 300, 300, 0, 0, 180)
#
# 주의: 실행 전 컨트롤러 쪽에서 tcp_server_zeus.py가 먼저 떠 있어야 합니다.
#       (PuTTY로 접속 -> 서보 ON 확인 -> python tcp_server_zeus.py)

import socket
import sys

HOST = "192.168.0.23"   # 제우스 컨트롤러 IP - 필요시 수정
PORT = 9999              # tcp_server_zeus.py의 PORT와 반드시 동일해야 함
TIMEOUT = 30              # 초 단위. 로봇 동작이 오래 걸리면 늘리세요.


class ZeusRobotClient:
    """tcp_server_zeus.py에 접속해 명령을 보내고, 응답(DONE/ERROR)까지 기다리는 동기식 클라이언트."""

    def __init__(self, host=HOST, port=PORT, timeout=TIMEOUT):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.settimeout(timeout)
        self.sock.connect((host, port))
        # 서버가 접속 직후 보내는 환영 메시지("서버에 연결되었습니다!") 한 줄 소비
        try:
            welcome = self._recv_line()
            print(f"[서버] {welcome}")
        except socket.timeout:
            pass

    def _recv_line(self):
        data = self.sock.recv(1024)
        if not data:
            raise ConnectionError("서버가 연결을 종료했습니다.")
        return data.decode('utf-8').strip()

    def _send_and_wait(self, payload):
        self.sock.send(payload.encode('utf-8'))
        while True:
            reply = self._recv_line()
            print(f"[서버] {reply}")
            if (reply == "DONE" or reply.startswith("ERROR")
                    or reply == "UNKNOWN_CMD" or reply.startswith("POS:")):
                return reply

    def move(self, x, y, z, rz, ry, rx):
        """지정 좌표(mm, deg)로 이동. 완료(DONE) 또는 오류(ERROR:...)까지 블로킹."""
        coords = ",".join(str(v) for v in (x, y, z, rz, ry, rx))
        return self._send_and_wait("MOVE:" + coords)

    def jog(self, joint_index, delta_deg):
        """지정한 조인트(1~6) 하나만 현재 위치 기준 delta_deg만큼 상대 회전."""
        if not (1 <= joint_index <= 6):
            raise ValueError("joint_index는 1~6 사이여야 합니다")
        return self._send_and_wait(f"JOG:{joint_index},{delta_deg}")
    def get_pose(self):
        """
        현재 로봇 자세를 조회합니다.
        반환값: dict {
            "joints": [j1, j2, j3, j4, j5, j6],   # 실패 시 None
            "cartesian": [x, y, z, rz, ry, rx]     # 서버가 못 준 경우 None
        }
        """
        reply = self._send_and_wait("GETPOS")
        if not reply.startswith("POS:"):
            raise RuntimeError(f"위치 조회 실패: {reply}")

        body = reply[len("POS:"):]
        jnt_part, _, pos_part = body.partition("|")

        def parse_floats(s):
            try:
                vals = [float(v) for v in s.split(",")]
                return vals
            except ValueError:
                return None  # "NA,NA,..." 이거나 파싱 불가한 경우

        joints = parse_floats(jnt_part)
        cartesian = parse_floats(pos_part)

        return {"joints": joints, "cartesian": cartesian}

    def move_joints(self, joints):
        """저장된 조인트 각도 리스트([j1..j6])로 절대 이동."""
        if len(joints) != 6:
            raise ValueError("joints는 6개 값이어야 합니다")
        coords = ",".join(str(v) for v in joints)
        return self._send_and_wait("MOVEJ:" + coords)
    def start_sequence(self):
        """서버에 미리 정의된 박스 파지-이동-배치 시퀀스를 트리거."""
        return self._send_and_wait("START")

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def _print_usage():
    print("사용법:")
    print("  python3 zeus_client.py move X Y Z Rz Ry Rx      (예: python3 zeus_client.py move 300 300 300 0 0 180)")
    print("  python3 zeus_client.py jog 조인트번호(1-6) 각도  (예: python3 zeus_client.py jog 6 15)")
    print("  python3 zeus_client.py start")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        _print_usage()
        sys.exit(1)

    cmd = sys.argv[1].lower()

    try:
        with ZeusRobotClient() as robot:
            if cmd == "move":
                if len(sys.argv) != 8:
                    _print_usage()
                    sys.exit(1)
                coords = [float(v) for v in sys.argv[2:8]]
                result = robot.move(*coords)
            elif cmd == "jog":
                if len(sys.argv) != 4:
                    _print_usage()
                    sys.exit(1)
                joint_index = int(sys.argv[2])
                delta = float(sys.argv[3])
                result = robot.jog(joint_index, delta)
            elif cmd == "start":
                result = robot.start_sequence()
            else:
                _print_usage()
                sys.exit(1)

            if result.startswith("ERROR"):
                sys.exit(1)

    except ConnectionRefusedError:
        print(f"연결 실패: {HOST}:{PORT}에 접속할 수 없습니다. "
              f"컨트롤러에서 tcp_server_zeus.py가 실행 중인지 확인하세요.")
        sys.exit(1)
    except socket.timeout:
        print("응답 시간 초과. 로봇이 오류 상태이거나 서보가 꺼져있을 수 있습니다.")
        sys.exit(1)
