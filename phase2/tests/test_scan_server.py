"""scan_server: スキャンを受け取って画面を出すサーバーのテスト。

判定(掃引)そのものは回さない(時間がかかる。中身は scan_picker.App のまま)。
受け取り・合言葉・Host の確認・番号ごとの画面とやりとりを、実際にサーバーを
立てて HTTP で確かめる。
"""

import io
import json
import threading
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pytest
import trimesh

import mesh_env as M
import route_env as R
import scan_server as srvmod


def _scan_zip():
    """合成経路を、Scaniverse の書き出しと同じ形(上がY・単位m の OBJ の zip)にする。"""
    mesh = M.env_to_mesh(*R.build_route())
    mesh.invert()
    m = mesh.copy()
    m.apply_transform(np.linalg.inv(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])))
    m.apply_scale(0.01)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("Scan/scan.obj", m.export(file_type="obj"))
        z.writestr("Scan/scan.mtl", "newmtl main\n")
    return buf.getvalue()


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    data = tmp_path_factory.mktemp("scans")
    token = srvmod.load_token(data)
    registry = srvmod.Registry(data)
    box = {}
    ready = threading.Event()

    def on_ready(s):
        box["srv"] = s
        ready.set()

    t = threading.Thread(target=srvmod.serve, args=(registry, token, 0),
                         kwargs={"ready": on_ready}, daemon=True)
    t.start()
    assert ready.wait(30)
    port = box["srv"].server_address[1]
    yield {"base": f"http://127.0.0.1:{port}", "token": token, "data": data, "port": port}
    box["srv"].shutdown()


def _req(server, path, data=None, key=True, headers=None, method=None):
    h = dict(headers or {})
    if key:
        h["X-Odoriba-Key"] = server["token"]
    r = urllib.request.Request(server["base"] + path, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(r, timeout=120) as res:
            return res.status, res.read(), res.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers


@pytest.fixture(scope="module")
def uploaded(server):
    code, body, _ = _req(server, "/scans", _scan_zip(),
                         headers={"Content-Type": "application/zip"})
    assert code == 200, body
    return json.loads(body)


def test_upload_gives_an_id_and_the_page_url(uploaded):
    assert srvmod.SCAN_ID.match(uploaded["id"])
    assert uploaded["url"] == f"/s/{uploaded['id']}/"


def test_upload_is_kept_outside_the_repository_folder(server, uploaded):
    assert (server["data"] / uploaded["id"] / "scan.zip").is_file()


def test_page_with_the_key_in_the_url_sets_a_cookie(server, uploaded):
    code, body, headers = _req(server, f"{uploaded['url']}?k={server['token']}", key=False)
    assert code == 200
    assert "<html" in body.decode("utf-8")
    assert "odoriba_k=" in headers["Set-Cookie"] and "HttpOnly" in headers["Set-Cookie"]
    # 画面が後から使うやりとりは、クッキーだけで通る
    cookie = {"Cookie": f"odoriba_k={server['token']}"}
    code, body, _ = _req(server, f"{uploaded['url']}floor", key=False, headers=cookie)
    assert code == 200
    floor = json.loads(body)
    assert floor["scan"].startswith("scan/")     # 画面からの相対で /s/<番号>/scan/ を指す
    code, _, _ = _req(server, uploaded["url"] + floor["scan"], key=False, headers=cookie)
    assert code == 200


@pytest.mark.parametrize("path", ["/s/{id}/", "/s/{id}/floor", "/"])
def test_requests_without_the_key_are_refused(server, uploaded, path):
    code, _, _ = _req(server, path.format(id=uploaded["id"]), key=False)
    assert code == 403


def test_upload_without_the_key_is_refused(server):
    code, _, _ = _req(server, "/scans", _scan_zip(), key=False)
    assert code == 403


def test_unknown_host_is_refused(server, uploaded):
    code, _, _ = _req(server, uploaded["url"], headers={"Host": f"evil.example:{server['port']}"})
    assert code == 403


def test_a_file_that_is_not_a_zip_is_refused_and_not_kept(server):
    before = {p.name for p in server["data"].iterdir()}
    code, body, _ = _req(server, "/scans", b"not a zip")
    assert code == 400 and "zip" in json.loads(body)["error"]
    assert {p.name for p in server["data"].iterdir()} == before


@pytest.mark.parametrize("path", ["/s/0123456789ab/", "/s/../token.txt", "/s/..%2Ftoken.txt/",
                                  "/token.txt"])
def test_unknown_or_odd_paths_are_not_found(server, path):
    code, _, _ = _req(server, path)
    assert code == 404


def test_judge_checks_the_request_before_starting(server, uploaded):
    # 出発点が無い要求は、計算を始めずにエラー文を返す
    body = json.dumps({"items": "箱, 100, 45, 60", "goal": [1, 2, 3]}).encode()
    code, res, _ = _req(server, f"{uploaded['url']}judge", body, method="POST")
    assert code == 200 and "出発点" in json.loads(res)["error"]


def test_a_new_server_opens_a_scan_received_before(server, uploaded):
    # 立て直した後も、保存してある番号の画面を開ける
    again = srvmod.Registry(server["data"])
    assert again.get(uploaded["id"]) is not None
    assert again.get("../token") is None


def test_token_stays_the_same_across_restarts(server):
    assert srvmod.load_token(server["data"]) == server["token"]
