"""grasp_target_node_graspnet.py의 순수 기하 함수 합성 테스트 (ROS/torch/GraspNet 없이 실행).

    python3 -m pytest tests/ -q     (또는)     python3 tests/test_grasp_geometry.py

무거운 의존성(rclpy, torch, open3d, graspnet 등)은 가짜 모듈로 대체하고 numpy/scipy/cv2만 씀.
"""
import os
import sys
from unittest import mock

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def _stub_modules():
    names = ["open3d", "torch", "rclpy", "rclpy.node", "rclpy.qos", "sensor_msgs", "sensor_msgs.msg",
             "cv_bridge", "graspnet", "collision_detector", "data_utils", "graspnetAPI",
             "camera_base_transform", "zeus_client", "aruco_frame_localize"]
    for n in names:
        if n not in sys.modules:
            sys.modules[n] = mock.MagicMock(name=n)
    sys.modules["rclpy.node"].Node = type("Node", (), {})
    # scipy(array_api_compat)가 torch가 import돼 있으면 issubclass(x, torch.Tensor)를 검사함 - 진짜 클래스로 둠
    sys.modules["torch"].Tensor = type("Tensor", (), {})


_stub_modules()
import grasp_target_node_graspnet as g  # noqa: E402


# ---------------------------------------------------------------- 합성 장면: 테이블(z=0) 위 큐브
def look_at(pos, target, up=(0.0, 1.0, 0.0)):
    """월드 <- 카메라 4x4 (카메라: X 오른쪽, Y 아래, Z 전방)."""
    pos, target = np.asarray(pos, float), np.asarray(target, float)
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, np.asarray(up, float))
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(z, [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.c_[x, y, z]
    T[:3, 3] = pos
    return T


K = dict(fx=160.0, fy=160.0, cx=80.0, cy=60.0)
W, H = 160, 120
BOX_MIN = np.array([-0.015, -0.015, 0.0])
BOX_MAX = np.array([0.015, 0.015, 0.033])


def render(T_wc):
    """카메라 depth(m) 렌더링 + 카메라 좌표계 점군."""
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    d_cam = np.stack([(u - K["cx"]) / K["fx"], (v - K["cy"]) / K["fy"], np.ones_like(u, float)], -1)
    R, o = T_wc[:3, :3], T_wc[:3, 3]
    d_w = d_cam @ R.T
    t_best = np.full((H, W), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_plane = -o[2] / d_w[..., 2]
        ok = (d_w[..., 2] < 0) & (t_plane > 0)
        t_best = np.where(ok, t_plane, t_best)
        t1 = (BOX_MIN - o) / d_w
        t2 = (BOX_MAX - o) / d_w
        tn = np.nanmax(np.minimum(t1, t2), axis=-1)
        tf = np.nanmin(np.maximum(t1, t2), axis=-1)
        hit = (tn <= tf) & (tn > 0)
        t_best = np.where(hit & (tn < t_best), tn, t_best)
    depth = np.where(np.isfinite(t_best), t_best, 0.0)          # d_cam z = 1 이라 t = depth
    pts = (d_cam * depth[..., None])[depth > 0]
    return depth.astype(np.float32), pts


def to_frame(T_ab, pts):
    return pts @ T_ab[:3, :3].T + T_ab[:3, 3]


def dist_to_box(p):
    q = np.maximum(np.maximum(BOX_MIN - p, 0.0), p - BOX_MAX)
    return np.linalg.norm(q, axis=1)


def make_scene(shift_view1=(0.0, 0.0, 0.0)):
    T_w0 = look_at([0.0, 0.0, 0.38], [0.0, 0.0, 0.0])                        # front: 위에서 내려다봄
    T_w1 = look_at([-0.21, 0.0, 0.21], [0.0, 0.0, 0.015], up=(0, 0, 1))       # -x 쪽 45도
    T_w2 = look_at([0.21, 0.0, 0.21], [0.0, 0.0, 0.015], up=(0, 0, 1))        # +x 쪽 45도
    Ts = [T_w0, T_w1, T_w2]
    T_0w = np.linalg.inv(T_w0)
    depths, clouds, Ms = [], [], []
    for k, T in enumerate(Ts):
        dep, pc = render(T)
        M = T_0w @ T                                   # 시점 k 카메라 -> front
        clouds.append(to_frame(M, pc))
        depths.append(dep)
        Ms.append(M.copy())
    # 정합 오차 모의: 시점1의 점군은 옆으로 밀려 있는데 M은 모름(= 실제 잔차)
    clouds[1] = clouds[1] + np.asarray(shift_view1)
    return Ts, T_0w, depths, clouds, Ms


def world_of(T_0w, pts_c0):
    return to_frame(np.linalg.inv(T_0w), pts_c0)


# ---------------------------------------------------------------- 1) 폭 측정
def test_contiguous_extent_two_faces_kept():
    vals = np.r_[np.linspace(-0.016, -0.014, 5), np.linspace(0.014, 0.016, 5)]  # 옆면 두 개, 중심은 빈 공간
    lo, hi = g._contiguous_extent(vals, 0.008)
    assert abs((hi - lo) - 0.032) < 1e-9


def test_contiguous_extent_drops_detached_outliers():
    body = np.linspace(-0.015, 0.015, 31)
    phantom = np.array([0.035, 0.036, 0.040])
    lo, hi = g._contiguous_extent(np.r_[body, phantom], 0.008)
    assert abs(lo + 0.015) < 1e-9 and abs(hi - 0.015) < 1e-9


def test_measure_width_ignores_phantom():
    rng = np.random.default_rng(0)
    body = rng.uniform([-0.015, -0.01, -0.01], [0.015, 0.01, 0.01], (400, 3))
    phantom = rng.uniform([0.03, -0.005, -0.005], [0.04, 0.005, 0.005], (10, 3))
    R_cam = np.c_[[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]]    # 열: 접근=z, 닫힘=x, 제3=y
    w, c, nd = g.measure_grasp_width_m(np.r_[body, phantom], np.zeros(3), R_cam)
    assert abs(w - 0.030) < 0.002 and nd == 10


# ---------------------------------------------------------------- 5) 다물체 정렬 일관성
def test_combine_shifts():
    a = np.array([0.010, 0.0, 0.0])
    v, used, sp = g._combine_object_shifts([a, a + [0.002, 0, 0]], 0.006)
    assert v is not None and used == [0, 1]
    v, used, sp = g._combine_object_shifts([a, a + [0.02, 0, 0]], 0.006)
    assert v is None and abs(sp - 0.02) < 1e-9                  # 2개가 불일치 -> 기각
    v, used, sp = g._combine_object_shifts([a, a + [0.001, 0, 0], a + [0.03, 0, 0]], 0.006)
    assert used == [0, 1] and abs(v[0] - 0.0105) < 1e-9          # 3개 중 이상치만 제외


def test_match_one_to_one():
    view = [dict(center_uv=np.array([0.0, 0.0])), dict(center_uv=np.array([0.1, 0.0]))]
    front = [(0, np.array([0.005, 0.0])), (1, np.array([0.010, 0.0]))]
    m = g._match_clusters_1to1(front, view, 0.05)
    assert m[0][0] == 0 and 1 not in m                           # 같은 덩어리에 두 번 매칭 안 됨


def _two_box_cloud(offset):
    rng = np.random.default_rng(1)
    table = np.c_[rng.uniform(-0.15, 0.15, (6000, 2)), np.zeros(6000)]
    boxes = []
    for cx in (-0.05, 0.05):
        top = np.c_[rng.uniform(cx - 0.015, cx + 0.015, 300), rng.uniform(-0.015, 0.015, 300), np.full(300, 0.033)]
        boxes.append(top)
    P = np.vstack([table] + boxes) + offset
    return np.c_[P[:, 0], P[:, 1], 0.4 - P[:, 2]]               # 카메라가 위에서 봄(z = 깊이)


def test_multi_object_alignment_recovers_shift():
    pts0 = _two_box_cloud(np.zeros(3))
    ptsk = _two_box_cloud(np.array([0.004, -0.003, 0.0]))
    n0, d0, _ = g._oriented_plane(pts0)
    fcl = g._find_clusters(pts0, n0, d0, 0.008)
    h0 = pts0 @ n0 + d0
    ftops = [g._top_face_from_mask(pts0, c["mask"], h0, 0.004) for c in fcl]
    r = g._multi_object_top_alignment(fcl, ftops, ptsk, n0, d0, 0.008, 0.004, 0.006)
    assert r["d_top"] is not None and len(r["used"]) == 2
    assert np.linalg.norm(r["d_top"] - np.array([-0.004, 0.003, 0.0])) < 0.001


# ---------------------------------------------------------------- 3) 자유공간 카빙
def _phantom_skirt(T_0w, n=300, seed=2):
    """큐브 왼쪽(-x) 허공에 대각선 경사면(스커트) - front 시점이 만든 가짜 점."""
    rng = np.random.default_rng(seed)
    s = rng.uniform(0, 1, n)
    x = -0.045 + 0.03 * s                   # -45mm -> -15mm (큐브 면)
    z = 0.033 * s                           # 테이블 -> 큐브 윗면 높이
    y = rng.uniform(-0.012, 0.012, n)
    pw = np.c_[x, y, z]
    return to_frame(T_0w, pw), pw


def test_carving_removes_skirt_keeps_surfaces():
    Ts, T_0w, depths, clouds, Ms = make_scene()
    sk_c0, sk_w = _phantom_skirt(T_0w)
    n_true0 = len(clouds[0])
    clouds[0] = np.r_[clouds[0], sk_c0]
    keep, contrib = g.carve_free_space(clouds, depths, [K] * 3, Ms)
    true_kept = np.mean(np.r_[keep[0][:n_true0], keep[1], keep[2]])
    sk_keep = keep[0][n_true0:]
    far = np.minimum(dist_to_box(sk_w), sk_w[:, 2]) > 0.012
    assert true_kept > 0.99, true_kept
    assert not sk_keep[far].any(), sk_keep[far].sum()           # 진짜 표면에서 12mm 넘게 뜬 허공 점은 전부 제거
    assert contrib[0, 1] > 0                                    # -x 쪽 시점이 관통을 확인


def test_carving_keeps_single_view_side_face():
    Ts, T_0w, depths, clouds, Ms = make_scene()
    keep, _ = g.carve_free_space(clouds, depths, [K] * 3, Ms)
    pw = world_of(T_0w, clouds[1])
    side = (np.abs(pw[:, 0] + 0.015) < 1e-4) & (pw[:, 2] > 0.002)   # 시점1만 보는 -x 옆면
    assert side.sum() > 20 and keep[1][side].all()


def test_carving_tolerates_registration_error():
    Ts, T_0w, depths, clouds, Ms = make_scene(shift_view1=(0.003, 0.002, 0.0))
    keep, _ = g.carve_free_space(clouds, depths, [K] * 3, Ms)
    assert np.mean(np.concatenate(keep)) > 0.97


def test_compose_view_to_c0_matches_refine_formula():
    rng = np.random.default_rng(3)
    R = cv2.Rodrigues(np.array([0.01, -0.02, 0.005]))[0]   # scipy Rotation은 torch 가짜 모듈과 충돌
    info = dict(R=R.tolist(), pivot=[0.01, 0.02, 0.35], n0=[0, 0, -1.0], dz_m=0.002, d_apply=[0.003, -0.001, 0.0])
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.array([0.3, 0.1, -0.2]))[0]
    T[:3, 3] = [50.0, -20.0, 10.0]
    p = rng.normal(size=(5, 3)) * 0.1
    q = (p * 1000.0) @ T[:3, :3].T + T[:3, 3]
    q = q / 1000.0
    piv = np.array(info["pivot"])
    expect = (q - piv) @ R.T + piv + 0.002 * np.array([0, 0, -1.0]) + np.array(info["d_apply"])
    M = g.compose_view_to_c0(T, info)
    assert np.allclose(to_frame(M, p), expect)


# ---------------------------------------------------------------- 2) 물체별 후보
def test_pick_candidates_per_object():
    cands = [dict(score=1 - 0.01 * i, obj=1) for i in range(6)] + [dict(score=0.5, obj=0), dict(score=0.4, obj=0)]
    out = g.pick_candidates_per_object(cands, 5, 2)
    objs = [c["obj"] for c in out]
    assert objs.count(0) == 2 and len(out) == 5
    assert all(out[i]["score"] >= out[i + 1]["score"] for i in range(4))


# ---------------------------------------------------------------- 4) 기울기 + 몸체 간섭
def tool_R(tilt_deg, closing_horizontal=True):
    """로봇 TCP 회전(열 = X 닫힘, Y 제3, Z 접근). 수직 하강에서 +x 방향으로 tilt만큼 눕힘."""
    t = np.radians(tilt_deg)
    a = np.array([np.sin(t), 0.0, -np.cos(t)])         # 접근축(+x 쪽으로 기울며 아래로)
    x = np.array([0.0, 1.0, 0.0]) if closing_horizontal else np.array([np.cos(t), 0.0, np.sin(t)])
    y = np.cross(a, x)
    return np.c_[x, y, a]


TABLE = (np.array([0.0, 0.0, 1.0]), 0.0)


def test_tilt_angle():
    assert abs(g.approach_tilt_deg(tool_R(0)) - 0) < 1e-6
    assert abs(g.approach_tilt_deg(tool_R(60)) - 60) < 1e-6


def test_vertical_grasp_on_short_object_passes():
    ok, why = g.gripper_clearance(tool_R(0), [0, 0, -5.0], None, TABLE, np.array([0, 0, 1.0]), 100.0)
    assert ok, why


def test_horizontal_low_grasp_hits_table():
    ok, why = g.gripper_clearance(tool_R(90), [0, 0, 16.0], None, TABLE)
    assert not ok and "테이블" in why


def test_moderate_tilt_passes_without_obstacles():
    ok, why = g.gripper_clearance(tool_R(45), [0, 0, 16.0], None, TABLE)
    assert ok, why


def test_obstacle_side_matters():
    """같은 기울기라도 몸체가 지나가는 쪽에 다른 물체가 있으면 탈락, 반대쪽이면 통과."""
    R = tool_R(45)
    body_dir = -R[:, 2]                              # 몸체는 TCP 뒤쪽(-접근축)
    rng = np.random.default_rng(4)
    blob = rng.normal(size=(200, 3)) * 5.0
    tcp = np.array([0, 0, 16.0])
    behind = tcp + 90.0 * body_dir + blob            # 몸체가 있는 자리
    opposite = tcp - 90.0 * body_dir * np.array([1, 1, 0]) + np.array([0, 0, 40.0]) + blob
    ok1, why1 = g.gripper_clearance(R, tcp, behind, TABLE)
    ok2, why2 = g.gripper_clearance(R, tcp, opposite, TABLE)
    assert not ok1 and "점군" in why1
    assert ok2, why2


def test_object_between_fingers_is_not_collision():
    rng = np.random.default_rng(5)
    cube = rng.uniform([-15, -15, 0], [15, 15, 33], (2000, 3))   # 30mm 큐브, 최대개폭 45mm 안
    ok, why = g.gripper_clearance(tool_R(0), [0, 0, -5.0], cube, TABLE, np.array([0, 0, 1.0]), 100.0)
    assert ok, why


def _cylinder(diam_mm, n=3000, seed=8):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    z = rng.uniform(0, 48, n)
    r = diam_mm / 2.0
    return np.c_[r * np.cos(th), r * np.sin(th), z]


def test_cylinder_44mm_fits_physical_opening_but_50mm_does_not():
    """실제 개폭 49mm 기준: 44mm 원통은 손가락 사이에 들어가고, 50mm는 손가락과 간섭."""
    tcp = [0, 0, 10.0]
    ok, why = g.gripper_clearance(tool_R(0), tcp, _cylinder(44.0), TABLE, np.array([0, 0, 1.0]), 100.0)
    assert ok, why
    ok, why = g.gripper_clearance(tool_R(0), tcp, _cylinder(50.0), TABLE, np.array([0, 0, 1.0]), 100.0)
    assert not ok and "finger" in why


# ---------------------------------------------------------------- 노드 메서드 스모크 (가짜 로봇/GraspGroup)
class _Log:
    def info(self, *a): pass
    def warn(self, *a): pass
    def error(self, *a): pass


class _FakeCamBase:
    """베이스 = 카메라를 뒤집어 놓은 것(카메라 Z 전방 = 베이스 -Z), 카메라가 베이스 원점 위 400mm."""
    T = np.array([[1.0, 0, 0, 0], [0, -1.0, 0, 0], [0, 0, -1.0, 400.0], [0, 0, 0, 1]])

    def get_T_base_camera(self, pose):
        return self.T

    def camera_point_to_base(self, p, pose):
        return (self.T @ np.r_[np.asarray(p, float), 1.0])[:3]


class _FakeRobot:
    def get_pose(self):
        return {"cartesian": [0, 0, 400.0, 0.0, 0.0, 180.0], "joints": [0, 0, 0, 0, 0, 0]}

    def check_reachable(self, *a):
        return {"reachable": True, "joints": [0, 0, 0, 0, 0, 10.0]}


class _FakeGG:
    def __init__(self, scores, trans, rots):
        self.scores, self.translations, self.rotation_matrices = scores, trans, rots


def _node_self():
    from types import SimpleNamespace
    return SimpleNamespace(cam_base=_FakeCamBase(), robot=_FakeRobot(), get_logger=lambda: _Log(),
                           _save_debug_clouds=lambda *a, **k: None)


def test_select_and_log_grasp_smoke_per_object_and_clearance():
    rng = np.random.default_rng(6)
    table = np.c_[rng.uniform(-0.15, 0.15, (8000, 2)), np.full(8000, 0.40)]
    cubeA = np.c_[rng.uniform(-0.065, -0.035, 800), rng.uniform(-0.015, 0.015, 800), rng.uniform(0.367, 0.40, 800)]
    cubeB = np.c_[rng.uniform(0.035, 0.065, 800), rng.uniform(-0.015, 0.015, 800), rng.uniform(0.367, 0.40, 800)]
    cloud = np.r_[table, cubeA, cubeB]
    R_top = np.c_[[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]]          # 접근 = 카메라 +Z(= 베이스 -Z, 수직)
    R_side = np.c_[[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]            # 접근 = 카메라 +X = 수평, 테이블 가까이
    trans = [np.array([0.05, 0.0, 0.375])] * 6 + [np.array([-0.05, 0.0, 0.375])] * 2 + [np.array([-0.05, 0, 0.385])]
    rots = [R_top] * 8 + [R_side]
    scores = np.linspace(0.9, 0.1, len(trans))
    gg = _FakeGG(scores, np.array(trans), np.array(rots))
    obj_ids, n = g.assign_points_to_objects(cloud, np.array(trans))
    assert n == 2
    self = _node_self()
    cands = g.GraspNetLiveNode._select_and_log_grasp(self, gg, np.arange(len(trans)), (0.0, 0.0, 400.0),
                                                     np.full(len(trans), 30.0), None,
                                                     cloud_points_m=cloud, obj_ids=obj_ids)
    assert cands is not None and len(cands) == 5
    objs = {c["obj"] for c in cands}
    assert len(objs) == 2                                         # 점수 낮은 물체도 자리 보장
    assert all(c["idx"] != 8 for c in cands)                      # 수평 저공 접근은 탈락
    assert all(c["tilt_deg"] < 1.0 for c in cands)


def test_carve_views_smoke():
    Ts, T_0w, depths, clouds, Ms = make_scene()
    sk_c0, _ = _phantom_skirt(T_0w)
    clouds[0] = np.r_[clouds[0], sk_c0]
    colors = [np.zeros_like(c) for c in clouds]
    T_list = []
    for M in Ms:
        T = M.copy()
        T[:3, 3] *= 1000.0
        T_list.append(T)
    self = _node_self()
    out_c, out_col = g.GraspNetLiveNode._carve_views(self, clouds, colors, depths, [K] * 3, T_list, None,
                                                     ["front", "az0", "az90"], None)
    assert len(out_c[0]) < len(clouds[0]) and len(out_c[0]) == len(out_col[0])


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as e:  # noqa: BLE001
                fails += 1
                print(f"FAIL {name}: {e!r}")
    sys.exit(1 if fails else 0)
