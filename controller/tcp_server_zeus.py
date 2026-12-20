#!/usr/bin/python
# -*- coding: utf-8 -*-
#
# Zeus Robot (ZRA0503P-19090019 / Zeus PC: ZC1000) - TCP 서버 (업그레이드판)
# 외부 PC(클라이언트)로부터 명령을 받아 로봇을 제어합니다.
#   - START      : 박스 파지-이동-배치 자동 시퀀스 실행
#   - MOVE:x,y,z,rz,ry,rx : 지정한 XYZ 좌표로 즉시 이동
#
# 실행: python tcp_server_zeus.py
#
# 주의:
# - 실행 전 반드시 서보(모터) ON 상태여야 합니다. (servo off 상태면 rb.open()에서 즉시 오류)
# - 참고 예제와 달리 클라이언트별 스레드를 쓰지 않고 한 번에 하나의 명령만 순차 처리합니다.
#   (로봇 동작 중첩 방지를 위한 의도적인 설계입니다)

import socket
import time
import signal
import sys
import logging
import traceback

from i611_MCS import *
from i611_extend import *
from i611_io import *
from teachdata import *
from rbsys import *
from i611_common import *
from i611shm import *

# ------------------------------------------------------
# 로깅 설정
# ------------------------------------------------------
logging.basicConfig(
    format='[%(levelname)s] %(message)s',
    level=logging.INFO)
logger = logging.getLogger("ZeusServer")

# ------------------------------------------------------
# 서버 설정
# ------------------------------------------------------
HOST = "0.0.0.0"      # 모든 네트워크 인터페이스에서 접속 허용
PORT = 9999            # 외부 PC와 합의한 포트 번호 (필요시 변경)
TRIGGER_CMD = "START"  # 이 명령을 받으면 로봇 동작을 실행합니다


# ------------------------------------------------------
# 안전한 문자열 전송 헬퍼
# 한글 등 non-ASCII 문자열에 .encode('utf-8')를 바로 호출하면 Python 2.7에서
# 암묵적 ASCII 디코딩이 먼저 일어나 UnicodeDecodeError가 납니다. 이를 방지합니다.
# ------------------------------------------------------
def safe_send(client_socket, text):
    try:
        payload = text.encode('utf-8')
    except UnicodeDecodeError:
        # Python 2.7의 non-ascii byte 문자열을 올바르게 재인코딩
        payload = text.decode('utf-8').encode('utf-8')
    client_socket.send(payload)


# ------------------------------------------------------
# 그리퍼(DHA16) 제어 함수
# ------------------------------------------------------
def DHA16_Open():
    dout(48, '100')
    time.sleep(0.5)
    dout(48, '000')

def DHA16_Close():
    dout(48, '001')
    time.sleep(0.5)
    dout(48, '000')


# ------------------------------------------------------
# 박스 파지-이동-배치 동작
# (rb는 서버 시작 시 이미 연결된 객체를 재사용합니다)
# ------------------------------------------------------
def run_pick_and_place(rb):
    # 동작2 : 파지 전/후 위치 (접근/후퇴)
    p_pick_ready  = Position( 342.02, 353.51, 199.74, -1.31, 0.08, 179.95 )
    # 동작2 : 파지 위치
    p_pick        = Position( 342.07, 353.59, 153.13, -1.31, 0.02, -179.95 )
    # 동작3 : 파지 전/후 위치 (접근/후퇴)
    p_place_ready = Position( -305.38, 326.57, 193.78, 0.92, 0.29, 179.89 )
    # 동작3 : 파지 위치
    p_place       = Position( -305.29, 326.57, 153.67, 0.92, 0.20, 179.88 )

    m = MotionParam( jnt_speed=10, lin_speed=70 )
    rb.motionparam( m )

    rb.home()

    rb.move( p_pick_ready )
    DHA16_Open()

    rb.line( p_pick )
    DHA16_Close()

    rb.line( p_pick_ready )
    rb.line( p_place_ready )

    rb.line( p_place )
    DHA16_Open()

    rb.line( p_place_ready )
    rb.home()


# ------------------------------------------------------
# 클라이언트 한 명 처리 (스레드 없이 순차 처리)
# ------------------------------------------------------
def handle_client(client_socket, client_address, rb):
    logger.info("클라이언트 %s 연결됨" % str(client_address))
    try:
        safe_send(client_socket, u"서버에 연결되었습니다!")

        while True:
            recv_data = client_socket.recv(1024)
            if not recv_data:
                logger.info("클라이언트 %s 연결 종료" % str(client_address))
                break

            command = recv_data.strip()
            logger.info("수신: %s" % command)

            if command == TRIGGER_CMD:
                try:
                    safe_send(client_socket, u"RUNNING")
                    run_pick_and_place(rb)
                    safe_send(client_socket, u"DONE")
                    logger.info("동작 완료")
                except Exception as e:
                    logger.error("로봇 동작 중 오류: %s" % str(e))
                    try:
                        safe_send(client_socket, u"ERROR:%s" % str(e))
                    except Exception:
                        # 오류 메시지 자체를 못 보내는 경우를 대비한 최후의 폴백
                        client_socket.send(b"ERROR:UNKNOWN")

            elif command.startswith("MOVE:"):
                try:
                    coords_str = command[len("MOVE:"):]
                    parts = coords_str.split(",")
                    if len(parts) != 6:
                        raise ValueError("좌표는 X,Y,Z,Rz,Ry,Rx 6개 값이어야 합니다")
                    x, y, z, rz, ry, rx = [float(p) for p in parts]

                    # 현재 posture(0~7)를 읽어서 그대로 넘겨줌.
                    # Position()에 posture를 안 넘기면 기본값 -1로 IK를 풀어서,
                    # 실제 로봇이 서 있는 posture와 다른 해를 고르다 관절 한계에 걸려
                    # "Unreachable point error"가 나는 문제를 방지.
                    cur_pos = rb.getpos()
                    cur_posture = int(cur_pos.pos2list()[7])

                    safe_send(client_socket, u"MOVING")
                    target = Position(x, y, z, rz, ry, rx, posture=cur_posture)
                    rb.move(target)
                    safe_send(client_socket, u"DONE")
                    logger.info("이동 완료: %s (posture=%d)" % (coords_str, cur_posture))
                except Exception as e:
                    logger.error("좌표 이동 중 오류: %s" % str(e))
                    try:
                        safe_send(client_socket, u"ERROR:%s" % str(e))
                    except Exception:
                        client_socket.send(b"ERROR:UNKNOWN")

            elif command.startswith("JOG:"):
                # 지정한 조인트(1~6) 하나만 현재 위치 기준 상대 회전 (나머지는 그대로 유지)
                # 형식: "JOG:조인트번호,각도"  예: "JOG:6,15" -> J6을 +15도
                try:
                    idx_str, delta_str = command[len("JOG:"):].split(",")
                    idx = int(idx_str)
                    delta = float(delta_str)
                    if idx < 1 or idx > 6:
                        raise ValueError("조인트 번호는 1~6 이어야 합니다")

                    safe_send(client_socket, u"MOVING")
                    cur_jnt = rb.getjnt()
                    kwargs = {"dj%d" % idx: delta}
                    cur_jnt.shift(**kwargs)
                    rb.move(cur_jnt)
                    safe_send(client_socket, u"DONE")
                    logger.info("J%d %+.2f deg 이동 완료" % (idx, delta))
                except Exception as e:
                    logger.error("조인트 이동 중 오류: %s" % str(e))
                    try:
                        safe_send(client_socket, u"ERROR:%s" % str(e))
                    except Exception:
                        client_socket.send(b"ERROR:UNKNOWN")
            elif command == "GETPOS":
                # 현재 조인트 각도(J1~J6) + 직교좌표(X,Y,Z,Rz,Ry,Rx)를 함께 반환
                # 형식: "POS:J1,J2,J3,J4,J5,J6|X,Y,Z,RZ,RY,RX"
                # 실제 SDK 확인 결과:
                #   Joint.jnt2list()     -> [j1,j2,j3,j4,j5,j6]                (순수 float 6개)
                #   Position.pos2list()  -> [x,y,z,rz,ry,rx, parent(Base), posture(int)]
                #                           (앞 6개만 좌표값, 뒤 2개는 기준좌표계/자세 인덱스라 제외해야 함)
                try:
                    cur_jnt = rb.getjnt()
                    jnt_vals = cur_jnt.jnt2list()
                    jnt_str = ",".join("%.6f" % v for v in jnt_vals)

                    cur_pos = rb.getpos()
                    pos_vals = cur_pos.pos2list()[:6]  # Base, posture는 제외하고 좌표 6개만
                    pos_str = ",".join("%.6f" % v for v in pos_vals)

                    safe_send(client_socket, u"POS:%s|%s" % (jnt_str, pos_str))
                    logger.info("위치 조회: J[%s] POS[%s]" % (jnt_str, pos_str))
                except Exception as e:
                    logger.error("위치 조회 중 오류: %s" % str(e))
                    try:
                        safe_send(client_socket, u"ERROR:%s" % str(e))
                    except Exception:
                        client_socket.send(b"ERROR:UNKNOWN")
            elif command.startswith("MOVEJ:"):
                # 6개 조인트 절대 각도로 이동. 형식: "MOVEJ:j1,j2,j3,j4,j5,j6"
                try:
                    coords_str = command[len("MOVEJ:"):]
                    parts = coords_str.split(",")
                    if len(parts) != 6:
                        raise ValueError("조인트는 J1~J6 6개 값이어야 합니다")
                    j1, j2, j3, j4, j5, j6 = [float(p) for p in parts]

                    safe_send(client_socket, u"MOVING")
                    target_jnt = Joint(j1, j2, j3, j4, j5, j6)
                    rb.move(target_jnt)
                    safe_send(client_socket, u"DONE")
                    logger.info("조인트 절대 이동 완료: %s" % coords_str)
                except Exception as e:
                    logger.error("조인트 절대 이동 중 오류: %s" % str(e))
                    try:
                        safe_send(client_socket, u"ERROR:%s" % str(e))
                    except Exception:
                        client_socket.send(b"ERROR:UNKNOWN")
            else:
                safe_send(client_socket, u"UNKNOWN_CMD")

    except Exception as e:
        logger.error("클라이언트 처리 중 오류: %s" % str(e))
        logger.error("상세 위치:\n%s" % traceback.format_exc())
    finally:
        client_socket.close()


# ------------------------------------------------------
# 메인: 로봇 연결(1회) + TCP 서버 실행(반복 대기)
# ------------------------------------------------------
def main():

    # 로봇 연결은 서버 시작 시 한 번만 초기화합니다 (명령마다 재연결하지 않음)
    rb = i611Robot()
    _BASE = Base()
    rb.open()
    IOinit( rb )
    data = Teachdata( "teach_data" )
    logger.info("로봇 연결 완료")

    # 그리퍼 파지 중심점을 TCP로 등록 (서버 재시작 시마다 매번 다시 설정해야 함)
    # J6 플랜지 -> 그리퍼 파지 중심점: Z방향 146.0mm 실측값 (settool_gripper.py 참고)
    GRIPPER_TOOL_ID = 1
    rb.settool(GRIPPER_TOOL_ID, 0.0, 0.0, 146.0, 0.0, 0.0, 0.0)
    rb.changetool(GRIPPER_TOOL_ID)
    logger.info("그리퍼 TCP 설정 완료 (tool id=%d, z_offset=146.0mm)" % GRIPPER_TOOL_ID)

    # 전역 이동 속도 설정 (MOVEJ/JOG/MOVE 등 모든 명령에 적용됨)
    # i611_MCS.py 문서 확인 결과:
    #   jnt_speed: 최대속도 대비 %  (기본값 5.0% - 이게 매우 느렸던 원인)
    #   lin_speed: mm/s 단위 절대속도 (기본값 5.0mm/s)
    # 캘리브레이션 데이터 수집(40개 자세 반복 이동) 시 기본값이 너무 느려서 조정.
    # 충돌 위험이 없는 것을 확인하셨다면 jnt_speed를 필요에 따라 조금씩 올려도 됩니다.
    # (30% 정도면 눈으로 움직임을 따라가며 안전 확인하기에 적당한 속도입니다.)
    default_motion = MotionParam( jnt_speed=10, lin_speed=20 )
    rb.motionparam( default_motion )
    logger.info("기본 이동 속도 설정 완료 (jnt_speed=30%%, lin_speed=50mm/s)")

    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind((HOST, PORT))
    server_socket.listen(5)
    logger.info("서버가 %s:%d 에서 시작되었습니다." % (HOST, PORT))

    # Ctrl+C 처리 - 소켓과 로봇 연결을 안전하게 정리하고 종료
    def signal_handler(sig, frame):
        logger.info("서버를 종료합니다.")
        try:
            server_socket.close()
        except Exception:
            pass
        try:
            rb.close()
        except Exception:
            pass
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    try:
        while True:
            logger.info("클라이언트 연결 대기 중...")
            client_socket, client_address = server_socket.accept()
            # 참고: 원본 예제와 달리 스레드로 분리하지 않고 순차 처리합니다.
            # (동시에 두 동작이 겹치면 로봇이 위험할 수 있어 의도적으로 단일 처리)
            handle_client(client_socket, client_address, rb)

    except Exception as e:
        logger.error("서버 실행 중 오류: %s" % str(e))
    finally:
        server_socket.close()
        rb.close()
        logger.info("서버가 종료되었습니다.")


if __name__ == "__main__":
    main()
