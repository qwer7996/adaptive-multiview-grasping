#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
그리퍼(EHPS-16-A-RA50) 파지 중심점을 TCP(Tool Center Point)로 등록합니다.
컨트롤러(Python 2.7, i611_MCS 환경)에서 실행합니다.

측정값: J6 플랜지 끝 → 그리퍼 파지 중심점 146.0 mm (Z축, 실측)
X, Y 오프셋은 그리퍼가 J6 회전축과 일치한다고 가정해 0으로 둡니다.
로봇을 움직이지 않고 TCP 설정값만 등록합니다.
"""

from i611_MCS import *

TOOL_ID = 1
OFFSET_X_MM = 0.0
OFFSET_Y_MM = 0.0
OFFSET_Z_MM = 146.0
OFFSET_RZ_DEG = 0.0
OFFSET_RY_DEG = 0.0
OFFSET_RX_DEG = 0.0


def main():
    rb = i611Robot()
    _BASE = Base()
    rb.open()

    print("현재 저장하려는 TCP 오프셋:")
    print("  Tool ID: %d" % TOOL_ID)
    print("  X=%.2f  Y=%.2f  Z=%.2f (mm)" % (OFFSET_X_MM, OFFSET_Y_MM, OFFSET_Z_MM))
    print("  Rz=%.2f  Ry=%.2f  Rx=%.2f (deg)" % (OFFSET_RZ_DEG, OFFSET_RY_DEG, OFFSET_RX_DEG))

    rb.settool(TOOL_ID, OFFSET_X_MM, OFFSET_Y_MM, OFFSET_Z_MM,
               OFFSET_RZ_DEG, OFFSET_RY_DEG, OFFSET_RX_DEG)
    print("settool 등록 완료.")

    rb.changetool(TOOL_ID)
    print("changetool(%d) 완료 - MOVE/MOVEJ 좌표는 그리퍼 파지 중심 기준으로 해석됩니다." % TOOL_ID)

    cur_pos = rb.getpos()
    print("\n[확인] TCP 적용 후 현재 위치(새 기준):")
    print(cur_pos.pos2list()[:6])

    rb.close()


if __name__ == "__main__":
    main()
