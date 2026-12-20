#!/usr/bin/python
# -*- coding: utf-8 -*-
"""ZEUS 컨트롤러(Python 2.7, i611_MCS)에서 실행: 로봇을 홈 자세로 이동합니다."""
from i611_MCS import *
from i611_extend import *
from i611_io import *
from teachdata import *
from rbsys import *
from i611_common import *
from i611shm import *


def main():
    rb = i611Robot()
    _BASE = Base()
    rb.open()
    IOinit(rb)
    m = MotionParam(jnt_speed=10, lin_speed=70)
    rb.motionparam(m)
    rb.home()
    rb.close()


if __name__ == '__main__':
    main()
