"""scan_picker: 判定のときに作っておいた立体表示を、待たずに出す所のテスト。

合成経路で小さな箱を1件だけ本当に判定する(約1分)。そのあと、
  - 「立体で見る」は判定し直さずにすぐ終わる(SP.judge を呼べなくしても通る)
  - すぐ出した場面は、今までどおり判定し直して作った場面と同じ
を確かめる。
"""

import numpy as np
import pytest

import mesh_env as M
import route_env as R
import scan_picker as PK

START, GOAL = (42.5, 42.5, 0.0), (447.5, 462.5, 20.0)


@pytest.fixture(scope="module")
def judged():
    mesh = M.env_to_mesh(*R.build_route())
    mesh.invert()
    app = PK.App(mesh, PK.view_of_mesh(mesh), num_carriers=2)
    app.jobs["j"] = {}
    app._run("j", list(START), list(GOAL), [("箱", 60.0, 40.0, 40.0)], "mover")
    assert app.jobs["j"]["state"] == "done", app.jobs["j"]
    return app


def test_rows_keep_a_ready_scene_but_not_the_raw_result(judged):
    row = judged.results["j"]["rows"][0]
    assert "_scene" in row
    assert "_result" not in row     # 持ち方の元データは場面を作ったら捨てる


def test_view_comes_back_at_once_without_judging_again(judged, monkeypatch):
    def no_judge(*a, **k):
        raise AssertionError("判定し直してはいけない")
    monkeypatch.setattr(PK.SP, "judge", no_judge)
    job, error = judged.submit_view("j", 0)
    assert error is None
    assert judged.jobs[job]["state"] == "done"


def test_ready_scene_matches_the_one_made_by_judging_again(judged):
    res = judged.results["j"]
    row = dict(res["rows"][0])
    ready = row.pop("_scene")
    judged.jobs["again"] = {}
    judged._run_view("again", res, row)
    again = judged.jobs["again"]
    assert again["state"] == "done", again
    again = again["scene"]
    assert set(ready) == set(again)
    assert ready["bottleneck"] == again["bottleneck"]
    assert len(ready["frames"]) == len(again["frames"])
    assert any(f["box"] is not None for f in ready["frames"])
    for a, b in zip(ready["frames"], again["frames"]):
        assert a["s"] == pytest.approx(b["s"])
        assert (a["clearance"] is None) == (b["clearance"] is None)
        if a["clearance"] is not None:
            assert a["clearance"] == pytest.approx(b["clearance"], abs=1e-6)
        assert (a["box"] is None) == (b["box"] is None)
        if a["box"] is not None:
            assert np.allclose(a["box"], b["box"])
