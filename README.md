# ZEUS 매니퓰레이터 비전 파지 (GraspNet / SAM2 + ROS 2)

RealSense RGB-D 입력으로 물체의 파지 자세를 추론하고, 핸드-아이 캘리브레이션으로 로봇 베이스 좌표로 바꿔 Pick & Place를 실행하는 ROS 2 노드입니다.

- 📄 관련 논문: "파지 기반 선택적 관측을 이용한 매니퓰레이터의 적응형 다중 시점 파지 기법" — 제22회 한국로봇종합학술대회(KRoC 2027) 투고 · *심사 중*
- 🏫 동의대학교 인공지능로봇연구소(RECS)

## 파이프라인

```
RealSense (color + aligned depth)
   │
   ├─ GraspNet 노드: 점군 → GraspNet-baseline 추론 → 후보 필터링 → Open3D 확인
   └─ SAM2 노드   : 클릭 → SAM2 마스크 + depth로 대략 위치 → 그 위로 카메라 이동(hover)
                     → 다시 측정해 정밀 위치 계산 (원근 왜곡 감소)
   │
   ▼
ChArUco 핸드-아이 캘리브레이션 (camera → base 변환)
   ▼
ZEUS 로봇 TCP 서버 → Pick & Place → 홈 복귀
```

## 설계 결정

| 문제 | 결정 |
|---|---|
| 테이블을 통째로 지우면 GraspNet 학습 분포에서 벗어나고 충돌 검사도 못 함 | RANSAC으로 테이블 평면을 찾고, 그 XY 범위 밖 배경만 제외 (테이블·물체는 유지) |
| 작업대 낭떠러지 벽면이 XY 필터를 통과함 | 카메라 기준 거리(Z) 상한 추가 |
| 모션 플래너가 없어 옆에서 접근하면 충돌 여부를 검증할 수 없음 | 접근축 기울기 상한 + 그리퍼·카메라 모델과 점군의 간섭 검사를 통과한 후보만 실행 |
| 목표 Z가 테이블 아래로 들어가 모터 과부하로 강제 종료된 사고 | 테이블 평면 Z 기준 안전 하한으로 클리핑 |
| 그리퍼 개폭(45 mm)보다 넓은 후보 | 추론 직후 후보에서 제외 |
| 회전 변환에서 부호·축을 실수할 위험 | `scipy` Rotation으로 ZYX Euler 추출 (기존 변환 모듈 컨벤션과 일치시킴) |
| 실제로 얼마나 성공하는지 근거가 없음 | 후보별 검증 결과(`results.csv`)와 실행 결과(`executions.csv`)를 나눠 기록하는 로거 추가 |

## 파일

```
ros2_nodes/
  grasp_target_node_graspnet.py   GraspNet 기반 파지 노드
  grasp_target_node_sam2.py       SAM2 클릭 → 2단계 재관측 파지 노드
  grasp_experiment_logger.py      파지 실험 정량 기록 (ROS/torch 의존성 없음)
```

## 실행 환경

- Ubuntu + ROS 2, `realsense2_camera` (`align_depth.enable:=true`)
- GraspNet-baseline (torch 1.11.0+cu113), SAM2, Open3D
- 연구실 장비 경로(`/home/rces/...`)와 `camera_base_transform.py`, `zeus_client.py`가 필요합니다. 이 저장소에는 노드 코드만 있습니다.

## 상태

- 진행 중입니다. 파지 성공률은 `grasp_experiment_logger`로 수집하고 있으며, 아직 정리된 수치는 없습니다.
- 옆에서만 잡을 수 있는 물체를 밀어서 위치를 바꾸는 Move/Push 로직은 아직 구현하지 않았습니다.
