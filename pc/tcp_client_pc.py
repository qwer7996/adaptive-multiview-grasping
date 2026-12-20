#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# 외부 PC - TCP 클라이언트 (업그레이드판)
# 제우스 로봇 서버(TCP)에 접속하여 명령을 보냅니다.
#   - start                       : 박스 파지-이동-배치 자동 시퀀스 트리거
#   - move x y z rz ry rx         : 지정한 XYZ 좌표로 즉시 이동 (예: move 300 300 300 0 0 180)
#   - movej j1 j2 j3 j4 j5 j6     : 지정한 조인트 각도로 즉시 이동 (예: movej 0.1 24.29 -163.98 -90.63 -1.32 1.74)
#   - getpos                      : 현재 위치 조회 (서버가 GETPOS를 처리하는 경우)
#   - quit                        : 종료
# Ctrl+C로도 안전 종료됩니다.
#
# 실행: python tcp_client_pc.py

import socket
import threading
import logging
import signal
import sys

logging.basicConfig(
    format='[%(levelname)s] %(message)s',
    level=logging.INFO)
logger = logging.getLogger("Client")

HOST = "192.168.0.23"   # 제우스 PC(서버)의 IP 주소 - 다르면 수정하세요
PORT = 9999               # 서버와 동일한 포트 번호


def receive_messages(client_socket):
    """서버로부터 오는 메시지를 수신하는 함수 (별도 스레드에서 실행)"""
    try:
        while True:
            data = client_socket.recv(1024)
            if not data:
                logger.info("서버와 연결이 종료되었습니다.")
                break
            message = data.decode('utf-8')
            logger.info(f"서버 응답: {message}")
    except Exception as e:
        logger.error(f"메시지 수신 중 오류: {e}")
    finally:
        client_socket.close()


def main():
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

    try:
        logger.info(f"서버 {HOST}:{PORT}에 연결 시도 중...")
        client_socket.connect((HOST, PORT))
        logger.info("서버에 연결되었습니다.")

        # Ctrl+C 처리
        def signal_handler(sig, frame):
            logger.info("클라이언트를 종료합니다.")
            client_socket.close()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)

        # 수신 스레드 시작 (클라이언트 쪽은 로봇을 직접 제어하지 않으므로 스레드 사용 안전)
        receive_thread = threading.Thread(
            target=receive_messages,
            args=(client_socket,),
            daemon=True
        )
        receive_thread.start()

        while True:
            message = input("명령 입력 (start / move x y z rz ry rx / movej j1..j6 / getpos / quit): ")

            if message.lower() == "quit":
                logger.info("프로그램을 종료합니다.")
                break

            parts = message.strip().split()

            if len(parts) > 0 and parts[0].lower() == "move":
                # move 300 300 300 0 0 180 형태 입력 처리
                if len(parts) != 7:
                    print("사용법: move x y z rz ry rx  (예: move 300 300 300 0 0 180)")
                    continue
                try:
                    coords = [float(p) for p in parts[1:]]
                except ValueError:
                    print("좌표는 숫자로만 입력해주세요.")
                    continue

                coords_str = ",".join(str(c) for c in coords)
                client_socket.send(("MOVE:" + coords_str).encode('utf-8'))
            elif len(parts) > 0 and parts[0].lower() == "movej":
                # movej j1 j2 j3 j4 j5 j6 형태 입력 처리 (조인트 각도, deg)
                if len(parts) != 7:
                    print("사용법: movej j1 j2 j3 j4 j5 j6  (예: movej 0.1 24.29 -163.98 -90.63 -1.32 1.74)")
                    continue
                try:
                    joints = [float(p) for p in parts[1:]]
                except ValueError:
                    print("조인트 각도는 숫자로만 입력해주세요.")
                    continue

                joints_str = ",".join(str(j) for j in joints)
                client_socket.send(("MOVEJ:" + joints_str).encode('utf-8'))
            else:
                # 서버는 대문자 "START"를 기대하므로 변환해서 전송
                client_socket.send(message.upper().encode('utf-8'))

    except ConnectionRefusedError:
        logger.error("서버에 연결할 수 없습니다. 서버가 실행 중인지, IP/포트가 맞는지 확인하세요.")
    except Exception as e:
        logger.error(f"클라이언트 실행 중 오류: {e}")
    finally:
        client_socket.close()
        logger.info("클라이언트가 종료되었습니다.")


if __name__ == "__main__":
    main()
