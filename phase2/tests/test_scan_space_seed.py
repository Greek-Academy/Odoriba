"""scan_space の塗りつぶしの起点を、出発点(near)の上から選ぶ所のテスト。

2026-12-01 に家のスキャンで、廊下の端を出発点にすると起点が壁際になって
止まったり、スキャンの外へ漏れて誤った答え(経路92cm)が出たりした。
距離場で選び直し、漏れた起点・出発点と別の空間の起点を捨てることを確かめる。

合成の形: 狭い部屋A(x 0〜40)と、壁を挟んだ広い部屋B(x 42〜400)。
出発点はAの壁際(x=34)に置く。候補のうち一番壁から遠いのはBの中にあるので、
Bを選ばずにAを選べるかを見る。
"""

import numpy as np
import pytest
import trimesh

import scan_space as ss

A_X, B_X0, B_X1, D, H = 40.0, 42.0, 400.0, 200.0, 250.0
NEAR = (34.0, 100.0, 0.0)


def _quad(corners, facing):
    """4つの角から、facing の向きを表にした面(三角形2枚)を作る。"""
    c = np.asarray(corners, dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    if np.dot(np.cross(c[1] - c[0], c[2] - c[0]), facing) < 0:
        faces = faces[:, ::-1]
    return c, faces


def _room(x0, x1, open_far_side=False):
    """x0〜x1 の箱の部屋の面(内側を向く)。open_far_side なら x1 の壁を撮っていない。"""
    q = [
        ([(x0, 0, 0), (x1, 0, 0), (x1, D, 0), (x0, D, 0)], (0, 0, 1)),
        ([(x0, 0, H), (x1, 0, H), (x1, D, H), (x0, D, H)], (0, 0, -1)),
        ([(x0, 0, 0), (x1, 0, 0), (x1, 0, H), (x0, 0, H)], (0, 1, 0)),
        ([(x0, D, 0), (x1, D, 0), (x1, D, H), (x0, D, H)], (0, -1, 0)),
        ([(x0, 0, 0), (x0, D, 0), (x0, D, H), (x0, 0, H)], (1, 0, 0)),
    ]
    if not open_far_side:
        q.append(([(x1, 0, 0), (x1, D, 0), (x1, D, H), (x1, 0, H)], (-1, 0, 0)))
    return q


def _mesh(quads):
    verts, faces = [], []
    for corners, facing in quads:
        v, f = _quad(corners, np.array(facing, dtype=float))
        faces.append(f + 4 * len(verts))
        verts.append(v)
    return trimesh.Trimesh(np.vstack(verts), np.vstack(faces), process=False)


def _two_rooms(b_open):
    return _mesh(_room(0.0, A_X) + _room(B_X0, B_X1, open_far_side=b_open))


@pytest.mark.parametrize("b_open", [True, False], ids=["Bが漏れる", "Bは閉じている"])
def test_seed_is_chosen_in_the_room_of_the_start(b_open):
    # Bが漏れるなら「漏れた」で、閉じていても「出発点の真上が入らない」で、Bの起点は捨てる
    sp = ss.ScanSpace(_two_rooms(b_open), near=NEAR, confine_to_floor=False)
    assert sp.seed[0] < A_X
    assert not sp.leaked
    # 出発点の真上は空間に入っている(距離が正)
    assert sp.clearance_points([np.add(NEAR, (0, 0, 100.0))])[0] > 0


def test_start_next_to_a_wall_still_gets_a_seed():
    # 出発点を壁から4cmに置いても、上の候補から壁を離れた起点を選べる
    sp = ss.ScanSpace(_two_rooms(False), near=(36.0, 100.0, 0.0), confine_to_floor=False)
    assert sp.seed[0] < A_X
    assert sp.clearance_points([np.add(sp.seed, 0.0)])[0] > ss.LEAK_R


def test_error_when_every_seed_leaks():
    # 出発点のまわりが漏れる部屋しかなければ、答えを出さずにエラーにする
    mesh = _mesh(_room(B_X0, B_X1, open_far_side=True))
    with pytest.raises(ValueError, match="漏れた"):
        ss.ScanSpace(mesh, near=(150.0, 100.0, 0.0), confine_to_floor=False)


def test_seed_and_near_are_exclusive():
    mesh = _two_rooms(False)
    with pytest.raises(ValueError):
        ss.ScanSpace(mesh)
    with pytest.raises(ValueError):
        ss.ScanSpace(mesh, (20.0, 100.0, 100.0), near=NEAR)
