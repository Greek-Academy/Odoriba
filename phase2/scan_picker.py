"""
スキャンした空間で、出発点・目的地を自分で床に置き、家具の候補をまとめて
判定する画面。

    cd phase2
    python scan_picker.py <scan.obj>                 # http://localhost:8001 を開く
    python scan_picker.py --route                    # 検証用の合成経路(route_env)で
    python scan_picker.py <scan.obj> --furniture 180 60 40 --carriers 2

初回だけ、立体表示の部品を取ってくる: python fetch_viewer.py

画面はスマホの縦画面向けに、場面ごとに切り替わる(decisions.md 2026-12-01)。
PC のブラウザでも同じ画面で使える。スキャンはそのまま立体で出る(写真つき。Babylon.js)。
  ① ピンを立てる: 立体表示を画面いっぱいに出し、「出発点／目的地」を選んで床を
     タップ(クリック)するとピンが立つ。1本指で回す、2本指で動かす・つまんで寄る
  ② 家具を書く: 家具を1件ずつのカード(名前, 幅, 奥行, 高さ, 分かれば重さ)で書いて
     「判定する」。裏で掃引(1件あたり1〜3分)を回す(scan_candidates と同じ判定)
  ③ 結果: 終わった順に ○/△/× と理由が並ぶ。行をタップすると、上の立体表示に
     経路の線・一番厳しい所での家具と運ぶ人・当たる所の印が重なる(scan_scene)。
     その形は判定のときに作っておくので待たない。「▶ 運んでみる」で運ばれていく様子
以前は床の点を高さで色分けした図や、階ごとの間取り図に描き直していたが、
実際の家と見比べる手がかりが無く、使えなかった(decisions.md 2026-11-24)。

計算は時間がかかるので、要求を受けたらすぐ返し(ジョブ番号)、ブラウザが
進み具合を問い合わせる形にしている(同期APIにしない、という方針どおり)。
受け口は scan_server(標準ライブラリの http.server だけで動く)。
"""

import argparse
import atexit
import shutil
import tempfile
import threading
import traceback
import uuid
from pathlib import Path
from urllib.parse import quote

import numpy as np

import phase2_lstair as L
import scan_candidates as SC
import scan_plan as SP
import scan_scene as SCN
import scan_space as SS

PORT = 8001

# 立体表示に渡すファイルの種類(スキャンの形・材質・写真)
VIEW_TYPES = {".obj": "text/plain", ".mtl": "text/plain", ".jpg": "image/jpeg",
              ".jpeg": "image/jpeg", ".png": "image/png"}
VENDOR_TYPES = {".js": "application/javascript"}


def plain_name(name):
    """フォルダの直下に置いてよい、ただのファイル名なら返す(そうでなければ None)。

    最後の「/」より後ろを取り、ドライブ指定や区切りが残る名前は断る。Windows
    では folder / "D:x.obj" が別のドライブを指すので、名前だけを取っても
    フォルダの外に出られてしまう。
    """
    base = str(name).replace("\\", "/").rsplit("/", 1)[-1]
    if base in ("", ".", "..") or ":" in base:
        return None
    return base


def temp_dir():
    """終了時に消す一時フォルダを作る(展開したスキャンを残さない)。"""
    out = Path(tempfile.mkdtemp(prefix="odoriba_scan_"))
    atexit.register(shutil.rmtree, out, ignore_errors=True)
    return out


def view_of_scan(path, to_zup):
    """スキャンの元ファイルを、立体表示に渡せる形にする。

    戻り値は {"dir": 配るフォルダ, "file": OBJの名前, "to_zup": 行列}。zip なら
    中の OBJ・MTL・写真を一時フォルダに出す。OBJ を直接渡されたときは、同じ
    フォルダの MTL・写真をそのまま配る。to_zup は、元のファイルの座標を判定側の
    座標(上がZ・cm)に直す行列(scan_ingest.load_scan_zup の info["to_zup"])。
    OBJ でないもの(PLY など)は None を返す(呼び出し側で、読み込んだ形だけを出す)。
    """
    path = Path(path)
    if path.suffix.lower() == ".zip":
        import zipfile
        with zipfile.ZipFile(path) as z:
            # 判定側(scan_ingest.load_mesh)は、中の最初の .obj/.ply を読む。同じものを出す
            meshes = [n for n in z.namelist() if n.lower().endswith((".obj", ".ply"))]
            first = plain_name(meshes[0]) if meshes else None
            if first is None or not first.lower().endswith(".obj"):
                return None
            out = temp_dir()
            for name in z.namelist():
                base = plain_name(name)
                if base is None or Path(base).suffix.lower() not in VIEW_TYPES:
                    continue
                if base.lower().endswith(".obj") and name != meshes[0]:
                    continue
                with z.open(name) as src, open(out / base, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        return {"dir": out, "file": first, "to_zup": to_zup}
    if path.suffix.lower() != ".obj":
        return None
    return {"dir": path.resolve().parent, "file": path.name, "to_zup": to_zup}


def view_of_mesh(mesh):
    """判定側の座標(上がZ・cm)のメッシュを、立体表示に渡せる形にする。

    写真の無い合成経路や、OBJ でないスキャン(PLY など)用。立体表示は上がYなので、X軸まわりに-90度回して
    書き出し、行列で元に戻す。
    """
    import trimesh
    back = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    m = mesh.copy()
    m.apply_transform(np.linalg.inv(back))
    out = temp_dir()
    m.export(out / "scan.obj", include_normals=True)
    return {"dir": out, "file": "scan.obj", "to_zup": back.tolist()}


# 1件ずつ掃引するので、候補が多いと待ち時間が長くなる
MAX_ITEMS = 12
# 入力欄に最初から入れておく例(名前, 幅, 奥行, 高さ, 重さ)
DEFAULT_ITEMS = "ソファ, 180, 85, 80\n本棚, 90, 30, 180\n冷蔵庫, 60, 65, 170, 60"


def read_candidates(text):
    """入力欄の文字列を候補にする。(候補, 利用者に見せるエラー文 or None) を返す。

    読めない行が1つでもあれば判定しない(黙って落とすと、候補が減ったことに
    気づけないため)。
    """
    items, skipped = SC.parse_text(text)
    if skipped:
        return [], ("読めない行があります(名前, 幅, 奥行, 高さ の順に書く): "
                    + " / ".join(skipped))
    if not items:
        return [], "候補を1件以上書いてください"
    if len(items) > MAX_ITEMS:
        return [], f"候補は{MAX_ITEMS}件までにしてください(いま{len(items)}件)"
    for item in items:
        if SC.size_error(item):
            return [], SC.size_error(item)
    return items, None


def read_point(p):
    """床の1点 [x, y, z] を数値3つのリストにする(そう読めなければ None)。"""
    try:
        x, y, z = (float(v) for v in p)
    except (TypeError, ValueError):
        return None
    return [x, y, z] if np.isfinite([x, y, z]).all() else None


def can_view(row):
    """立体で見せられる候補か(掃引していない候補は、見せる姿勢が無い)。"""
    return row["verdict"] != "unknown" and not row.get("too_heavy_flat")


def margin_text(cm):
    """余裕(cm)を「余裕◯cm / あと◯cm足りない」の言葉にする。"""
    return f"余裕{cm:.0f}cm" if cm >= 0 else f"あと{-cm:.0f}cm足りない"


def shown_row(row):
    """1件の結果を、画面の表に出す形にする(文言は scan_candidates のもの)。"""
    return dict(SC.row_parts(row), verdict=row["verdict"], can_view=can_view(row))


class App:
    """読み込んだスキャンと、判定ジョブの状態を持つ。

    画面にはスキャンの元ファイルをそのまま立体で出し(view)、空間(ScanSpace)は
    判定のときに出発点の上を起点にして作る。起点を自動で選ぶと、つながっていない
    小さな部屋に入って、そこにしか置けなくなることがあるため。一度作った
    空間は、次の出発点がその中にあれば使い回す(作るのに約1分かかる)。
    """

    def __init__(self, mesh, view, num_carriers, seed=None, items_text=DEFAULT_ITEMS):
        self.mesh = mesh
        self.view = view      # 立体表示に渡すファイルと行列(view_of_scan / view_of_mesh)
        self.num_carriers = num_carriers
        self.fixed_seed = seed
        self.items_text = items_text
        # 判定中は carried_weight が L.CARRIER_PRESET を一時的に書き換えるので、
        # 既定値は起動時に控えたものを使う
        self.default_preset = L.CARRIER_PRESET
        self.space = None
        self.route = None     # いまの中心線の (出発点, 目的地)
        self.results = {}     # 判定ジョブ -> 立体表示を作り直すのに要る値
        self.jobs = {}
        self.lock = threading.Lock()   # 中心線は ScanSpace に1つなので判定は1件ずつ

    def floor_json(self):
        return {"scan": "scan/" + quote(self.view["file"]),
                "to_zup": self.view["to_zup"],
                "carriers": self.num_carriers, "items": self.items_text,
                "presets": [{"key": k, "label": f"{SC.PRESET_TEXT[k]}(1人{kg:.0f}kgまで)"}
                            for k, kg in L.CARRIER_PRESETS.items()],
                "preset": self.default_preset,
                "legend": SC.LEGEND, "notes": list(SC.NOTES)}

    def _ensure_space(self, job, start):
        sp = self.space
        if sp is not None and float(sp.clearance_points([np.asarray(start) + [0, 0, 100]])[0]) > 0:
            return sp
        self.jobs[job] = {"state": "running", "message": "空間を作っています(約1分)..."}
        self.space, self.route = None, None
        if self.fixed_seed:
            space = SS.ScanSpace(self.mesh, self.fixed_seed)
        else:
            space = SS.ScanSpace(self.mesh, near=start)   # 出発点の上から起点を選ぶ
        if space.leaked:
            # 漏れた空間での判定は信用できないので、答えを出さない(使い回しもしない)
            raise ValueError("空間がスキャンの外へ漏れました(撮れていない壁がある)。"
                             "出発点を別の所に置くか、撮り直してください")
        self.space = space
        return space

    def _ensure_route(self, job, start, goal):
        """出発点・目的地の中心線を持つ空間を返す(同じ経路なら作り直さない)。"""
        space = self._ensure_space(job, start)
        key = (tuple(start), tuple(goal))
        if self.route != key:
            self.jobs[job] = {"state": "running", "message": "経路を作っています..."}
            space.build_centerline(start, goal)
            self.route = key
        return space

    def submit(self, start, goal, items, carried_by):
        job = uuid.uuid4().hex[:8]
        self.jobs[job] = {"state": "running", "message": "順番を待っています..."}
        threading.Thread(target=self._run, args=(job, start, goal, items, carried_by),
                         daemon=True).start()
        return job

    def _run(self, job, start, goal, items, carried_by):
        try:
            # 候補ごとに家具の寸法(phase2_lstair の変数)を差し替えて判定するので、
            # 必ず lock の中で1件ずつ動かす(並行に動かすと寸法が混ざる)
            with self.lock:
                space = self._ensure_route(job, start, goal)
                shown = []
                # 判定の途中でも、終わった候補は立体で見られるように先に置く
                res = self.results[job] = {"rows": [], "start": start, "goal": goal,
                                           "carried_by": carried_by}

                def progress():
                    # 状態は丸ごと差し替える(問い合わせ側が読んでいる途中で変えない)
                    self.jobs[job] = {
                        "state": "running", "rows": list(shown),
                        "message": f"判定中 {len(shown)}/{len(items)} 件"
                                   "(1件あたり1〜3分)..."}

                def on_row(row):
                    # 立体表示の形は、持ち方が残っている今のうちに作る(同じ lock の
                    # 中なので、家具の寸法の差し替えが他の判定と混ざらない)
                    result = row.pop("_result", None)
                    if result is not None and can_view(row):
                        try:
                            row["_scene"] = self._scene(space, row, result, carried_by)
                        except Exception:
                            traceback.print_exc()   # 作れなければ、見るときに計算し直す
                    res["rows"].append(row)
                    shown.append(shown_row(row))
                    progress()

                progress()
                SC.judge_candidates(space, items, num_carriers=self.num_carriers,
                                    carried_by=carried_by, log=lambda *_: None,
                                    on_row=on_row)
                length = space.centerline.s_total
            self.jobs[job] = {"state": "done", "rows": shown, "length": length}
        except Exception as e:
            traceback.print_exc()
            self.jobs[job] = {"state": "error", "message": str(e)}

    def submit_view(self, judged_job, index):
        """判定済みの候補1件を立体表示に重ねる形にするジョブを始める。
        (ジョブ番号, エラー文) を返す。"""
        res = self.results.get(judged_job)
        if res is None or not isinstance(index, int) or not 0 <= index < len(res["rows"]):
            return None, "その候補は見つかりません(もう一度判定してください)"
        if not can_view(res["rows"][index]):
            return None, "この候補は立体で見せられません"
        job = uuid.uuid4().hex[:8]
        scene = res["rows"][index].get("_scene")
        if scene is not None:
            self.jobs[job] = {"state": "done", "scene": scene}
            return job, None
        self.jobs[job] = {"state": "running", "message": "順番を待っています..."}
        threading.Thread(target=self._run_view, args=(job, res, res["rows"][index]),
                         daemon=True).start()
        return job, None

    def _scene(self, space, row, result, carried_by):
        """判定の結果(位置ごとの持ち方を含む)を、立体表示に重ねる形にする。
        lock の中で呼ぶ(家具の寸法をモジュールの変数で差し替えるため)。"""
        a, b, up = row["carried_as"]
        with SC.furniture_dims(a, b, up), SC.carried_weight(row.get("weight_kg"), carried_by):
            # 寄る位置は、表の判定を決めた位置にそろえる(余裕が一番小さい
            # 位置とは違うことがある)
            scene = SCN.result_scene(space, result, self.num_carriers,
                                     np.linalg.inv(np.array(self.view["to_zup"])),
                                     focus_s=row["s"], no_pose=bool(row["no_pose_s"]))
        parts = SC.row_parts(row)
        c = row["capacity_cm"]
        scene.update(name=row["name"], size=parts["size"], reason=parts["reason"],
                     ok=bool(not row["no_pose_s"] and c is not None and c >= 0),
                     furniture_only=margin_text(scene["furniture_only_cm"]))
        return scene

    def _run_view(self, job, res, row):
        """持ち方が残っていない候補(場面を作れなかったもの)を、判定し直して見せる。"""
        try:
            a, b, up = row["carried_as"]
            with self.lock:
                space = self._ensure_route(job, res["start"], res["goal"])
                self.jobs[job] = {"state": "running",
                                  "message": "立体表示を作っています(1〜3分)..."}
                with SC.furniture_dims(a, b, up),                         SC.carried_weight(row.get("weight_kg"), res["carried_by"]):
                    # tilt_detail なしだと、重さで決まる上限の傾きも試すので、
                    # 表より少し甘い値が出る。表と同じ傾きの格子で判定する
                    result = SP.judge(space, num_carriers=self.num_carriers, rrt=False,
                                      tilt_detail=True, log=lambda *_: None)
                scene = self._scene(space, row, result, res["carried_by"])
            self.jobs[job] = {"state": "done", "scene": scene}
        except Exception as e:
            traceback.print_exc()
            self.jobs[job] = {"state": "error", "message": str(e)}


PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1, viewport-fit=cover">
<title>Odoriba</title>
<script src="/vendor/babylon.js"></script>
<script src="/vendor/babylonjs.loaders.min.js"></script>
<style>
 * { box-sizing: border-box; }
 html, body { margin: 0; height: 100%; }
 body { font-family: -apple-system, "Hiragino Sans", "Yu Gothic UI", "Meiryo", sans-serif; color: #333;
        display: flex; flex-direction: column; height: 100vh; height: 100dvh; overflow: hidden;
        -webkit-text-size-adjust: 100%; }
 button, input, select { font: inherit; }
 header { display: flex; align-items: center; justify-content: space-between; background: #fff;
          padding: 6px 14px; padding-top: max(6px, env(safe-area-inset-top)); border-bottom: 1px solid #eee; }
 header button.back { color: #2c6fbb; font-size: 16px; min-width: 76px; background: none; border: 0;
                      padding: 8px 0; text-align: left; }
 header .title { font-weight: bold; font-size: 17px; }
 header .step { color: #888; font-size: 13px; min-width: 76px; text-align: right; }
 #stage { position: relative; overflow: hidden; background: #f2f2f2; flex: 0 0 45%; }
 body.s1 #stage { flex: 1 1 auto; }
 #view { width: 100%; height: 100%; display: block; outline: none; touch-action: none; }
 #info { position: absolute; left: 8px; top: 8px; max-width: calc(100% - 16px); font-size: 12px; color: #fff;
         background: rgba(0,0,0,0.55); padding: 4px 8px; border-radius: 6px; pointer-events: none; }
 #tag { position: absolute; display: none; transform: translate(-50%, -140%); pointer-events: none;
        background: rgba(255,255,255,0.93); border: 2px solid #c0392b; border-radius: 6px;
        padding: 3px 8px; font-weight: bold; font-size: 13px; white-space: nowrap; }
 #tag.ok { border-color: #27ae60; }
 .panel { display: none; flex: 1 1 auto; overflow-y: auto; padding: 12px 16px;
          padding-bottom: max(16px, env(safe-area-inset-bottom)); }
 body.s2 #p2, body.s3 #p3 { display: block; }
 body.s2 #info, body.s3 #info { display: none; }   /* 操作の説明はピンを立てる画面だけ */
 /* ① は立体表示の上に重ねる */
 #p1 { display: none; position: absolute; left: 10px; right: 10px; bottom: max(10px, env(safe-area-inset-bottom));
       background: rgba(255,255,255,0.95); border-radius: 14px; padding: 10px 12px;
       box-shadow: 0 2px 12px rgba(0,0,0,0.2); }
 body.s1 #p1 { display: block; }
 .seg { display: flex; background: #eee; border-radius: 10px; padding: 3px; gap: 3px; }
 .seg button { flex: 1; border: 0; background: none; padding: 9px 0; border-radius: 8px; font-size: 15px; }
 .seg button.on { background: #2c6fbb; color: #fff; font-weight: bold; }
 .small { font-size: 13px; color: #555; margin: 6px 0; }
 .muted { font-size: 12px; color: #888; }
 details summary { color: #2c6fbb; font-size: 13px; cursor: pointer; margin: 4px 0; }
 input[type=range] { width: 100%; }
 .main { display: block; width: 100%; border: 0; border-radius: 12px; padding: 13px; margin-top: 8px;
         background: #2c6fbb; color: #fff; font-size: 16px; font-weight: bold; }
 .main:disabled { background: #b8c9dd; }
 .card { border: 1px solid #ddd; border-radius: 12px; padding: 8px 10px; margin-bottom: 8px; }
 .card .top { display: flex; gap: 8px; align-items: center; }
 .card .top input { flex: 1; font-weight: bold; }
 .card .top button { border: 0; background: none; color: #c0392b; font-size: 14px; padding: 6px 2px; }
 .card .dims { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-top: 6px; }
 .card label { font-size: 11px; color: #777; display: block; }
 .card input { width: 100%; border: 1px solid #ccc; border-radius: 8px; padding: 7px 8px; font-size: 16px; }
 .add { display: block; width: 100%; border: 1px dashed #2c6fbb; color: #2c6fbb; background: none;
        border-radius: 12px; padding: 11px; font-size: 15px; }
 .who { display: flex; justify-content: space-between; align-items: center; margin: 12px 0 4px; font-size: 14px; }
 .who select { font-size: 15px; padding: 5px; border-radius: 8px; max-width: 60%; }
 .err { color: #c0392b; font-size: 14px; margin: 6px 0; }
 #status { font-size: 14px; font-weight: bold; margin: 2px 0 8px; }
 .res { border: 1px solid #ddd; border-radius: 12px; padding: 8px 10px; margin-bottom: 8px;
        display: flex; gap: 10px; align-items: flex-start; }
 .res.tap { cursor: pointer; }
 .res.sel { border: 2px solid #2c6fbb; background: #f3f8fd; }
 .res .mark { font-size: 24px; font-weight: bold; width: 26px; text-align: center; line-height: 1.1; flex: none; }
 .res.ok .mark { color: #27ae60; } .res.close .mark { color: #d68910; }
 .res.ng .mark { color: #c0392b; } .res.unknown .mark, .res.wait .mark { color: #aaa; }
 .res .t { font-size: 15px; font-weight: bold; }
 .res .r { font-size: 13px; color: #444; }
 .res .k { font-size: 12px; color: #777; }
 #play { display: none; background: #f6f8fa; border-radius: 12px; padding: 8px 10px; margin-bottom: 10px; }
 #headline { font-size: 13px; font-weight: bold; }
 #play .btns { display: flex; gap: 6px; margin: 6px 0; }
 #play .btns button { flex: 1; border: 1px solid #2c6fbb; color: #2c6fbb; background: #fff; border-radius: 10px;
                      padding: 8px 4px; font-size: 14px; }
 #play .btns button.go { background: #2c6fbb; color: #fff; }
 #posText { font-size: 13px; }
 #notes ul { margin: 4px 0; padding-left: 18px; font-size: 12px; color: #555; }
</style></head><body class="s1">
<header>
 <button class="back" id="back" onclick="goBack()"></button>
 <div class="title" id="title"></div>
 <div class="step" id="step"></div>
</header>
<div id="stage">
 <canvas id="view"></canvas><div id="tag"></div><div id="info"></div>
 <div id="p1">
  <div class="seg">
   <button id="mStart" class="on" onclick="setMode('start')">● 出発点</button>
   <button id="mGoal" onclick="setMode('goal')">■ 目的地</button>
  </div>
  <div class="small" id="placed"></div>
  <details><summary>上の階に隠れて見えないとき: 高さで隠す</summary>
   <input id="cut" type="range" min="0" max="1000" value="1000">
   <div class="muted" id="cutText">隠していない</div>
  </details>
  <button class="main" id="next1" onclick="go(2)" disabled>次へ: 家具を書く</button>
 </div>
</div>
<div class="panel" id="p2">
 <div id="cards"></div>
 <button class="add" onclick="addCard()">＋ 家具を足す</button>
 <div class="who"><span>重さを書いた家具を運ぶのは</span><select id="by"></select></div>
 <div class="err" id="err2"></div>
 <button class="main" id="judgeBtn" onclick="judge()">判定する</button>
 <div class="muted">幅・奥行・高さは cm。重さ(kg)は分かれば書く(書くと、その重さで傾けられる角度まで判定する)</div>
</div>
<div class="panel" id="p3">
 <div id="play">
  <div id="headline"></div>
  <div class="btns">
   <button class="go" id="playBtn" onclick="togglePlay()">▶ 運んでみる</button>
   <button onclick="goWorst()">一番厳しい所へ</button>
  </div>
  <input id="pos" type="range" min="0" max="0" step="0.02" value="0">
  <div id="posText"></div>
  <details><summary>線の色と、表示の見方</summary>
   <div class="muted">緑=余裕あり / 黄=5cm未満 / 赤=足りない / 紫=持てる姿勢が無い・手が届かない。「一番厳しい所」は判定を決めた位置。家具と人は、各位置で試した中で一番余裕のある持ち方。位置(15cmごと)の間は、動きが見やすいよう形をなめらかにつないでいるだけで、その途中で引っかからないかは確かめていない</div>
  </details>
 </div>
 <div id="status"></div>
 <div id="list"></div>
 <div class="err" id="viewStatus"></div>
 <details id="notes" style="display: none"><summary>判定の注意</summary></details>
</div>
<script>
let F = null, mode = 'start', pts = {start: null, goal: null};
let scene = null, engine = null, cam = null, bounds = null, unit = 1, pins = {start: null, goal: null};
let R = null;       // 重ねて表示している結果(無ければ null)
let faceSign = 1;   // 面の頂点の並びから出した向きに掛けて、「部屋の内側を向く向き」にする符号
const NAMES = {start: '出発点', goal: '目的地'};
const PIN_COLORS = {start: '#27ae60', goal: '#c0392b'};
function setMode(m) {
  mode = m;
  document.getElementById('mStart').className = m === 'start' ? 'on' : '';
  document.getElementById('mGoal').className = m === 'goal' ? 'on' : '';
}
// 元のファイルの座標 -> 判定側の座標(上がZ・cm)
function toZup(v) {
  return F.to_zup.slice(0, 3).map(r => r[0] * v.x + r[1] * v.y + r[2] * v.z + r[3]);
}
// 向き(法線)を判定側の座標にしたときの、上向きの成分(-1〜1)
function upOf(n) {
  const r = F.to_zup, v = [0, 1, 2].map(i => r[i][0] * n.x + r[i][1] * n.y + r[i][2] * n.z);
  return v[2] / Math.hypot(v[0], v[1], v[2]);
}
function showPlaced(msg) {
  const where = ['start', 'goal'].map(k => NAMES[k] + ': ' +
    (pts[k] ? '置いた(高さ ' + Math.round(pts[k][2]) + 'cm)' : 'まだ置いていない'));
  document.getElementById('placed').textContent = (msg ? msg + ' / ' : '') + where.join(' / ');
  document.getElementById('next1').disabled = !(pts.start && pts.goal);
}
function putPin(k, p) {
  if (pins[k]) pins[k].dispose(false, true);   // 材質も一緒に消す(置き直すたびに溜めない)
  const h = 60 / unit, r = 9 / unit;   // ピンの長さ60cm・頭の半径9cmを、ファイルの単位にする
  const mat = new BABYLON.StandardMaterial('pin-' + k, scene);
  mat.emissiveColor = BABYLON.Color3.FromHexString(PIN_COLORS[k]);
  mat.disableLighting = true;
  const stem = BABYLON.MeshBuilder.CreateCylinder('stem', {height: h, diameterTop: r * 0.5, diameterBottom: 0}, scene);
  stem.position.y = h / 2;
  const head = BABYLON.MeshBuilder.CreateSphere('head', {diameter: r * 2}, scene);
  head.position.y = h;
  const pin = BABYLON.Mesh.MergeMeshes([stem, head], true);
  pin.material = mat;
  pin.position.copyFrom(p);
  pin.isPickable = false;
  pin.renderingGroupId = 1;   // 壁の向こうにあっても見えるよう、最後に描く
  pins[k] = pin;
}
// 面の向き(頂点の並びから出す。長さは面積の2倍)。部品の getNormal は、頂点に
// 付いた向きに合わせて符号を変えるので、角の丸められた向きでは当てにならない
function rawNormal(mesh, face) {
  const idx = mesh.getIndices(), pos = mesh.getVerticesData(BABYLON.VertexBuffer.PositionKind);
  const v = k => { const i = idx[face * 3 + k] * 3; return new BABYLON.Vector3(pos[i], pos[i + 1], pos[i + 2]); };
  const a = v(0), n = BABYLON.Vector3.Cross(v(1).subtract(a), v(2).subtract(a));
  return BABYLON.Vector3.TransformNormal(n, mesh.getWorldMatrix());
}
// 一番低い所(床があるはず)の水平な面が、上向きと下向きのどちらで多く出るかを見て、
// 「部屋の内側を向く向き」の符号を決める(scan_space._floor_facing_z と同じ考え方)
function findFaceSign(meshes) {
  let up = 0, down = 0;
  const top = bounds.min.y + 0.1 * (bounds.max.y - bounds.min.y);
  for (const m of meshes) {
    const idx = m.getIndices(), pos = m.getVerticesData(BABYLON.VertexBuffer.PositionKind);
    for (let f = 0; f < idx.length / 3; f++) {
      const y = (pos[idx[f * 3] * 3 + 1] + pos[idx[f * 3 + 1] * 3 + 1] + pos[idx[f * 3 + 2] * 3 + 1]) / 3;
      if (y > top) continue;
      const n = rawNormal(m, f), len = n.length();
      if (len === 0) continue;
      if (n.y / len > 0.9) up += len; else if (n.y / len < -0.9) down += len;
    }
  }
  return down > up ? -1 : 1;
}
// 画面の (x, y) で、見えている面のうち一番手前のものを返す。
// 当たり判定は一番手前の面しか返さないので、裏から見ている面(描かれていない)や
// 隠している高さより上の面に当たったら、その少し先から探し直す
function pickVisible(x, y) {
  const ray = scene.createPickingRay(x, y, BABYLON.Matrix.Identity(), scene.activeCamera);
  const cutY = scene.clipPlane ? -scene.clipPlane.d : Infinity;
  const step = bounds.max.subtract(bounds.min).length() * 1e-4;
  for (let i = 0; i < 80; i++) {
    const h = scene.pickWithRay(ray, m => m.isPickable);
    if (!h || !h.hit) return null;
    const n = rawNormal(h.pickedMesh, h.faceId).scale(faceSign);
    if (h.pickedPoint.y <= cutY && BABYLON.Vector3.Dot(n, ray.direction) < 0) return {point: h.pickedPoint, normal: n};
    ray.origin = h.pickedPoint.add(ray.direction.scale(step));
  }
  return null;
}
function onTap(x, y) {
  const hit = pickVisible(x, y);
  if (!hit) { showPlaced('何もない所です。床の上をタップしてください'); return; }
  if (upOf(hit.normal) < 0.7) { showPlaced('そこは壁か天井です。床の上をタップしてください'); return; }
  pts[mode] = toZup(hit.point).map(v => Math.round(v * 10) / 10);
  putPin(mode, hit.point);
  if (mode === 'start') setMode('goal');
  showPlaced();
}
function setCut() {
  const s = document.getElementById('cut'), t = s.value / s.max;
  if (t >= 1) { scene.clipPlane = null; document.getElementById('cutText').textContent = '隠していない'; return; }
  const y = bounds.min.y + (bounds.max.y - bounds.min.y) * t;
  scene.clipPlane = new BABYLON.Plane(0, 1, 0, -y);   // y より上を描かない
  document.getElementById('cutText').textContent = '高さ ' + Math.round(toZup({x: 0, y: y, z: 0})[2]) + 'cm より上を隠している';
}
async function startView() {
  const info = document.getElementById('info');
  if (typeof BABYLON === 'undefined') {
    info.textContent = '立体表示の部品がありません。phase2 で「python fetch_viewer.py」を一度実行してから、サーバーを立て直してください';
    return;
  }
  const canvas = document.getElementById('view');
  engine = new BABYLON.Engine(canvas, true, {preserveDrawingBuffer: true});
  scene = new BABYLON.Scene(engine);
  scene.useRightHandedSystem = true;   // ファイルの座標をそのまま使う(左右を反転させない)
  scene.clearColor = new BABYLON.Color4(0.95, 0.95, 0.95, 1);
  new BABYLON.HemisphericLight('light', new BABYLON.Vector3(0.3, 1, 0.2), scene);
  info.textContent = 'スキャンを読み込んでいます...';
  const cut = F.scan.lastIndexOf('/') + 1;
  const t0 = Date.now();
  let res;
  try {
    res = await BABYLON.SceneLoader.ImportMeshAsync('', F.scan.slice(0, cut), F.scan.slice(cut), scene, ev => {
      if (ev.lengthComputable) info.textContent = 'スキャンを読み込んでいます... ' + Math.round(100 * ev.loaded / ev.total) + '%';
    });
  } catch (e) {
    info.textContent = 'スキャンを読み込めませんでした: ' + e.message;
    return;
  }
  const meshes = res.meshes.filter(m => m.getTotalVertices() > 0);
  let min = null, max = null;
  for (const m of meshes) {
    m.computeWorldMatrix(true);
    const b = m.getBoundingInfo().boundingBox;
    min = min ? BABYLON.Vector3.Minimize(min, b.minimumWorld) : b.minimumWorld.clone();
    max = max ? BABYLON.Vector3.Maximize(max, b.maximumWorld) : b.maximumWorld.clone();
  }
  bounds = {min, max};
  // 部屋の内側を向いた面だけ描く。外から見ると、手前の壁や天井が透けて中が見える
  // (サンドボックスと同じ見え方)。この設定(右手系)で読み込むと、ふつうのスキャン
  // (面が撮った人の側を向く)は、頂点の並びから出した向きが内側と逆(符号 -1)になり、
  // そのまま内側の面が描かれる。符号が逆のファイル(面が外を向いている)は、面を
  // 裏返して同じ形にそろえる(描く面と、クリックで当たる面を食い違わせない)
  if (findFaceSign(meshes) > 0) for (const m of meshes) m.flipFaces(false);
  faceSign = -1;
  for (const m of meshes) {
    if (!m.material) m.material = new BABYLON.StandardMaterial('scan', scene);
    const mat = m.material;
    mat.backFaceCulling = true;
    if (mat.diffuseTexture) {       // 写真つきなら、照明をかけずに写真の色のまま出す
      mat.emissiveTexture = mat.diffuseTexture;
      mat.disableLighting = true;
    } else {
      m.convertToFlatShadedMesh();   // 写真が無いときは、面ごとの陰で形が分かるようにする
      mat.diffuseColor = new BABYLON.Color3(0.8, 0.8, 0.82);
      mat.specularColor = new BABYLON.Color3(0, 0, 0);
    }
  }
  unit = Math.hypot(F.to_zup[0][0], F.to_zup[1][0], F.to_zup[2][0]);   // ファイルの1単位が何cmか
  const center = min.add(max).scale(0.5), size = max.subtract(min).length();
  cam = new BABYLON.ArcRotateCamera('cam', -Math.PI / 3, Math.PI / 3.2, size * 1.1, center, scene);
  cam.minZ = size / 2000; cam.maxZ = size * 20;
  cam.lowerRadiusLimit = size / 200; cam.upperRadiusLimit = size * 5;
  cam.wheelDeltaPercentage = 0.03;
  cam.panningSensibility = 2000 / size;
  cam.pinchDeltaPercentage = 0.01;   // 2本指でつまむ量に比例して寄る(スキャンの大きさによらない)
  cam.attachControl(canvas, true);
  // 回すためのドラッグでは置かない(動かさずに離したときだけ置く)
  scene.onPointerObservable.add(pi => {
    if (pi.type === BABYLON.PointerEventTypes.POINTERTAP && pi.event.button === 0) onTap(scene.pointerX, scene.pointerY);
  });
  document.getElementById('cut').oninput = setCut;
  engine.runRenderLoop(() => { stepPlay(); scene.render(); placeTag(); });
  document.getElementById('pos').oninput = ev => { stopPlay(); showAt(+ev.target.value); follow(1); };
  window.addEventListener('resize', () => engine.resize());
  const touch = 'ontouchstart' in window;
  info.textContent = (touch ? '1本指で回す・2本指で動かす/つまんで寄る。床をタップするとピン'
                            : 'ドラッグで回す・右ドラッグで動かす・ホイールで寄る。床をクリックするとピン') +
    ' (運ぶ人 ' + F.carriers + '人)';
  console.log('scan loaded in ' + ((Date.now() - t0) / 1000).toFixed(1) + 's');
  showPlaced();
}
// ---- 判定の結果を、同じ立体表示に重ねる ----
const C3 = hex => BABYLON.Color3.FromHexString(hex);
function plainMat(name, hex, lit) {
  const mat = new BABYLON.StandardMaterial(name, scene);
  if (lit) { mat.diffuseColor = C3(hex); mat.specularColor = new BABYLON.Color3(0, 0, 0); mat.twoSidedLighting = true; }
  else { mat.emissiveColor = C3(hex); mat.disableLighting = true; }
  mat.backFaceCulling = false;
  return mat;
}
// 頂点の並び(x, y, z, ...)と三角形から、後で頂点を差し替えられる部品を作る
function rawMesh(name, positions, indices, hex) {
  const m = new BABYLON.Mesh(name, scene), vd = new BABYLON.VertexData(), normals = [];
  BABYLON.VertexData.ComputeNormals(positions, indices, normals);
  vd.positions = positions; vd.indices = indices; vd.normals = normals;
  vd.applyToMesh(m, true);
  m.material = plainMat(name, hex, true);
  m.isPickable = false;
  m.alwaysSelectAsActiveMesh = true;   // 頂点を差し替えるので、古い範囲で描画を省かせない
  return m;
}
function setVerts(m, positions, indices) {
  const normals = [];
  BABYLON.VertexData.ComputeNormals(positions, indices, normals);
  m.updateVerticesData(BABYLON.VertexBuffer.PositionKind, positions);
  m.updateVerticesData(BABYLON.VertexBuffer.NormalKind, normals);
}
const V3 = (a, i) => new BABYLON.Vector3(a[i || 0], a[(i || 0) + 1], a[(i || 0) + 2]);
function lineColor(c) { return c === null ? '#8e44ad' : c < 0 ? '#c0392b' : c < 5 ? '#f1c40f' : '#27ae60'; }
// その位置の余裕。持てる姿勢が無い・手が届かない位置は null(壁との距離ではないので cm で言わない)
function wallClearance(f) { return f.box === null || f.reach ? null : f.clearance; }
function clearResult() {
  stopPlay();
  if (R) for (const m of R.meshes) m.dispose(false, true);
  R = null;
  document.getElementById('tag').style.display = 'none';
  document.getElementById('play').style.display = 'none';
}
function showResult(d) {
  clearResult();
  const meshes = [], fr = d.frames, w = d.bottleneck.frame;
  // 経路の線: 位置と位置の間を、両端の余裕の小さい方の色で塗る。壁の向こうでも見えるよう最後に描く
  for (let i = 0; i + 1 < fr.length; i++) {
    const a = wallClearance(fr[i]), b = wallClearance(fr[i + 1]);
    const t = BABYLON.MeshBuilder.CreateTube('seg', {path: [V3(fr[i].at), V3(fr[i + 1].at)], radius: 2.5 / unit, tessellation: 6}, scene);
    t.material = plainMat('seg', lineColor(a === null || b === null ? null : Math.min(a, b)), false);
    t.isPickable = false; t.renderingGroupId = 1;
    meshes.push(t);
  }
  // 一番厳しい所に持てる姿勢が無いこともあるので、形は姿勢のある位置のもので作っておく(showAt が差し替える)
  const first = fr.find(f => f.box !== null);
  const box = rawMesh('furniture', first.box, d.box_tris, '#2c6fbb');
  const people = first.people.map((v, k) => rawMesh('carrier' + k, v, d.people_tris, '#e07b39'));
  meshes.push(box, ...people);
  // 当たる所(その姿勢で一番余裕の小さい点)の印。姿勢が無い位置なら、経路の上の家具の高さあたりに出す
  const ok = d.ok;
  const mark = BABYLON.MeshBuilder.CreateSphere('mark', {diameter: 12 / unit}, scene);
  mark.material = plainMat('mark', ok ? '#27ae60' : '#c0392b', false);
  if (d.bottleneck.contact) mark.position = V3(d.bottleneck.contact);
  else { mark.position = V3(fr[w].at); mark.position.y += 60 / unit; }
  mark.isPickable = false; mark.renderingGroupId = 1;
  meshes.push(mark);
  R = {d, meshes, box, people, mark, t: w, playing: false};
  const tag = document.getElementById('tag');
  tag.textContent = d.reason.split('(')[0];
  tag.className = ok ? 'ok' : '';
  document.getElementById('headline').textContent = d.name + ' ' + d.size + ': ' + d.reason +
    ' / 家具だけなら' + d.furniture_only;
  const pos = document.getElementById('pos');
  pos.max = fr.length - 1;
  document.getElementById('play').style.display = 'block';
  goWorst();
}
// 2つの頂点の並びを、割合 u でつなぐ
function mix(a, b, u) {
  if (u <= 0) return a;
  if (u >= 1) return b;
  const out = new Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] + (b[i] - a[i]) * u;
  return out;
}
// 経路上の位置 t(0〜位置の数-1。小数なら、前後の位置の間)の家具と人を表示する。
// 判定したのは整数の位置だけ。間は、見やすいよう形をつないでいるだけ
function showAt(t) {
  if (!R) return;
  const d = R.d, n = d.frames.length;
  t = Math.max(0, Math.min(n - 1, t));
  R.t = t;
  document.getElementById('pos').value = t;
  const i = Math.min(Math.floor(t), Math.max(n - 2, 0)), a = d.frames[i], b = d.frames[Math.min(i + 1, n - 1)];
  let u = t - i;
  // 片方に持てる姿勢が無いときは、つながずに近い方をそのまま出す
  if (a.box === null || b.box === null) u = u < 0.5 ? 0 : 1;
  const near = u < 0.5 ? a : b, has = near.box !== null;
  // 数字は判定した位置のものだけを出す(間の値はつながない)
  const c = has ? near.clearance : null;
  const ng = has && c < 0;
  R.box.setEnabled(has);
  R.people.forEach(m => m.setEnabled(has));
  if (has) {
    setVerts(R.box, mix(a.box, b.box, u), d.box_tris);
    R.box.material.diffuseColor = C3(ng ? '#c0392b' : '#2c6fbb');
    R.people.forEach((m, k) => { setVerts(m, mix(a.people[k], b.people[k], u), d.people_tris); m.material.diffuseColor = C3(ng ? '#c0392b' : '#e07b39'); });
  }
  const sCm = a.s + (b.s - a.s) * (t - i);
  const where = '出発点から ' + (sCm / 100).toFixed(1) + 'm / ' + (d.length / 100).toFixed(1) + 'm: ';
  document.getElementById('posText').textContent = where + (!has ? '持てる姿勢が無い' :
    near.reach ? '手が届かない' :
    ng ? 'あと' + Math.max(1, Math.round(-c)) + 'cm足りない' : '余裕' + Math.round(c) + 'cm') +
    (Math.abs(t - d.bottleneck.frame) < 0.01 ? ' (一番厳しい所)' : '');
}
// 一番厳しい所(表の判定を決めた位置)を表示し、そこへ視点を寄せる。上の階の床で隠れないよう、その上を隠す
function goWorst() {
  if (!R) return;
  stopPlay();
  const d = R.d, w = d.bottleneck.frame;
  showAt(w);
  const s = document.getElementById('cut');
  const top = d.frames[w].at[1] + 240 / unit;
  if (top < bounds.max.y) { s.value = Math.ceil(s.max * (top - bounds.min.y) / (bounds.max.y - bounds.min.y)); setCut(); }
  cam.setTarget(R.mark.position.clone());
  cam.radius = 420 / unit;
  cam.beta = Math.min(cam.beta, 1.05);
}
function stopPlay() {
  if (R) R.playing = false;
  document.getElementById('playBtn').textContent = '▶ 運んでみる';
}
function togglePlay() {
  if (!R) return;
  if (R.playing) { stopPlay(); return; }
  if (R.t >= R.d.frames.length - 1) showAt(0);
  R.playing = true;
  document.getElementById('playBtn').textContent = '■ 止める';
}
const PLAY_SPEED = 60;   // 運んでいく速さ(cm/秒)
// 描くたびに呼ぶ: 再生中なら、経った時間のぶんだけ位置を進め、視点を家具に付いていかせる
function stepPlay() {
  if (!R || !R.playing) return;
  const d = R.d, n = d.frames.length;
  if (n < 2) { stopPlay(); return; }
  const i = Math.min(Math.floor(R.t), n - 2), ds = Math.max(1, d.frames[i + 1].s - d.frames[i].s);
  const dt = Math.min(engine.getDeltaTime(), 100) / 1000;   // 画面が止まっていた後に飛ばない
  const t = R.t + PLAY_SPEED * dt / ds;
  showAt(t);
  follow(Math.min(1, dt * 3));
  if (t >= n - 1) stopPlay();
}
// 視点の中心を、いま表示している位置へ寄せる(rate=1 ならすぐ、小さければ少しずつ)
function follow(rate) {
  const fr = R.d.frames, j = Math.min(Math.floor(R.t), Math.max(fr.length - 2, 0));
  const at = BABYLON.Vector3.Lerp(V3(fr[j].at), V3(fr[Math.min(j + 1, fr.length - 1)].at), R.t - j);
  at.y += 60 / unit;   // 床ではなく、家具の高さのあたりを見る
  cam.setTarget(BABYLON.Vector3.Lerp(cam.target, at, rate));
}
// 当たる所の印の上に、足りない量の札を出す(印が画面の外・カメラの後ろなら隠す)
function placeTag() {
  const tag = document.getElementById('tag');
  if (!R) return;
  const w = engine.getRenderWidth(), h = engine.getRenderHeight();
  const p = BABYLON.Vector3.Project(R.mark.position, BABYLON.Matrix.Identity(), scene.getTransformMatrix(), cam.viewport.toGlobal(w, h));
  const canvas = document.getElementById('view');
  if (p.z < 0 || p.z > 1 || p.x < 0 || p.x > w || p.y < 0 || p.y > h) { tag.style.display = 'none'; return; }
  tag.style.display = 'block';
  tag.style.left = (p.x * canvas.clientWidth / w) + 'px';
  tag.style.top = (p.y * canvas.clientHeight / h) + 'px';
}
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}
// ---- 画面の切り替え(① ピン → ② 家具 → ③ 結果) ----
const SCREENS = {
  1: {title: '出発点と目的地', back: ''},
  2: {title: '運びたい家具', back: '‹ ピン'},
  3: {title: '結果', back: '‹ 家具'},
};
let screen = 1;
function go(n) {
  screen = n;
  document.body.className = 's' + n;
  document.getElementById('title').textContent = SCREENS[n].title;
  document.getElementById('back').textContent = SCREENS[n].back;
  document.getElementById('step').textContent = n + ' / 3';
  // 立体表示の大きさが変わるので、描く大きさを合わせ直す
  requestAnimationFrame(() => { if (engine) engine.resize(); });
}
function goBack() { if (screen > 1) go(screen - 1); }
// ---- ② 家具のカード ----
const DIM_FIELDS = [['w', '幅'], ['d', '奥行'], ['h', '高さ'], ['kg', '重さkg']];
function addCard(v) {
  v = v || {};
  const card = el('div', undefined, 'card');
  const top = el('div', undefined, 'top');
  const name = el('input');
  name.placeholder = '名前(例: ソファ)'; name.value = v.name || ''; name.dataset.k = 'name';
  const del = el('button', '削除');
  del.onclick = () => { card.remove(); updateEstimate(); };
  top.append(name, del);
  const dims = el('div', undefined, 'dims');
  for (const [k, label] of DIM_FIELDS) {
    const box = el('div');
    const i = el('input');
    i.inputMode = 'decimal'; i.dataset.k = k; i.value = v[k] || '';
    i.placeholder = k === 'kg' ? '任意' : 'cm';
    box.append(el('label', label), i);
    dims.appendChild(box);
  }
  card.append(top, dims);
  document.getElementById('cards').appendChild(card);
  card.querySelectorAll('input').forEach(i => i.oninput = updateEstimate);
  updateEstimate();
  if (!v.name) name.focus();
}
// 入力欄の初期値(「名前, 幅, 奥行, 高さ[, 重さ]」の行)をカードにする
function cardsFromText(text) {
  for (const line of text.split('\\n')) {
    const p = line.split(/[,、，]/).map(s => s.trim());
    if (!p[0]) continue;
    addCard({name: p[0], w: p[1], d: p[2], h: p[3], kg: p[4]});
  }
}
function cardValues() {
  return [...document.querySelectorAll('#cards .card')].map(c => {
    const v = {};
    c.querySelectorAll('input').forEach(i => v[i.dataset.k] = i.value.trim());
    return v;
  }).filter(v => v.name || v.w || v.d || v.h || v.kg);
}
// サーバーに送る形(1行1件の文字列)にする。足りない欄があればエラー文を返す
function itemsText() {
  const vs = cardValues();
  if (!vs.length) return {error: '家具を1件以上書いてください'};
  const lines = [];
  for (let n = 0; n < vs.length; n++) {
    const v = vs[n], label = v.name || (n + 1) + '件目';
    if (!v.name) return {error: (n + 1) + '件目に名前を書いてください'};
    if (!v.w || !v.d || !v.h) return {error: label + ': 幅・奥行・高さを書いてください'};
    if (/[,、，]/.test(v.name)) return {error: label + ': 名前に「,」は使えません'};
    lines.push([v.name, v.w, v.d, v.h].concat(v.kg ? [v.kg] : []).join(', '));
  }
  return {text: lines.join('\\n'), names: vs.map(v => v.name)};
}
function updateEstimate() {
  const n = cardValues().length;
  document.getElementById('judgeBtn').textContent = n ?
    '判定する(' + n + '件で約' + Math.max(1, Math.round(n * 1.5)) + '〜' + n * 3 + '分)' : '判定する';
}
// ---- ③ 判定と結果 ----
let judged = null, judging = false, viewing = false, names = [], selected = -1, audio = null;
const LOST = 'サーバーと通信できませんでした(サーバーが動いているか確かめてください)';
// body があれば POST、無ければ GET。通信に失敗したら null を返す
async function ask(path, body) {
  try {
    const r = await fetch(path, body ? {method: 'POST', body: JSON.stringify(body)} : undefined);
    return await r.json();
  } catch (e) { return null; }
}
function status(t) { document.getElementById('status').textContent = t; }
function viewStatus(t) { document.getElementById('viewStatus').textContent = t; }
// 結果の一覧。終わっていない家具は「判定中」「順番待ち」の行で出す
function showList(rows, running) {
  const list = document.getElementById('list');
  list.replaceChildren();
  names.forEach((name, i) => {
    const r = rows[i];
    const card = el('div', undefined, 'res ' + (r ? r.verdict : 'wait'));
    const text = el('div');
    if (r) {
      card.appendChild(el('div', r.mark, 'mark'));
      text.append(el('div', r.name + ' ' + r.size, 't'), el('div', r.reason, 'r'));
      if (r.extras.length) text.appendChild(el('div', r.extras.join(' / '), 'k'));
      if (r.can_view) { card.classList.add('tap'); card.onclick = () => view(i); }
    } else {
      card.appendChild(el('div', '…', 'mark'));
      text.append(el('div', name, 't'),
                  el('div', running && i === rows.length ? '判定中...' : '順番待ち', 'r'));
    }
    if (i === selected) card.classList.add('sel');
    card.appendChild(text);
    list.appendChild(card);
  });
}
async function judge() {
  const it = itemsText();
  document.getElementById('err2').textContent = it.error || '';
  if (it.error) return;
  if (!pts.start || !pts.goal) { document.getElementById('err2').textContent = '出発点と目的地の両方を置いてください'; go(1); return; }
  if (judging) { go(3); return; }
  // 終わった音を鳴らすための準備(iPhone は、押したときに用意しないと鳴らない)
  try { audio = audio || new (window.AudioContext || window.webkitAudioContext)(); audio.resume(); } catch (e) {}
  const r = await ask('judge', {start: pts.start, goal: pts.goal, items: it.text,
                                carried_by: document.getElementById('by').value});
  if (!r) { document.getElementById('err2').textContent = LOST; return; }
  if (r.error) { document.getElementById('err2').textContent = r.error; return; }
  judged = r.job; judging = true; names = it.names; selected = -1;
  clearResult();
  viewStatus('');
  document.getElementById('notes').style.display = 'none';
  go(3);
  showList([], true);
  const t0 = Date.now();
  const poll = async () => {
    const s = await ask('status?job=' + r.job);
    if (!s) { judging = false; status(LOST); return; }
    showList(s.rows || [], s.state === 'running');
    if (s.state === 'running') {
      status(s.message + ' ' + Math.round((Date.now() - t0) / 1000) + '秒');
      setTimeout(poll, 1000);
      return;
    }
    judging = false;
    if (s.state === 'error') { status('判定できませんでした: ' + s.message); return; }
    status('経路 ' + Math.round(s.length) + 'cm を ' + F.carriers + '人で運ぶ場合。行をタップすると上に結果が出ます');
    document.getElementById('notes').style.display = 'block';
    chime();
    // 一番厳しい結果(並びは入力どおり)から、最初に見られるものを出しておく
    const first = (s.rows || []).findIndex(x => x.can_view);
    if (first >= 0 && selected < 0) view(first);
  };
  poll();
}
// 判定が全部終わったら、短い音を2回鳴らす
function chime() {
  if (!audio) return;
  try {
    [0, 0.22].forEach(t => {
      const o = audio.createOscillator(), g = audio.createGain();
      o.frequency.value = 880; o.connect(g); g.connect(audio.destination);
      g.gain.setValueAtTime(0.15, audio.currentTime + t);
      g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + t + 0.18);
      o.start(audio.currentTime + t); o.stop(audio.currentTime + t + 0.2);
    });
  } catch (e) {}
  if (navigator.vibrate) navigator.vibrate(150);
}
async function view(i) {
  if (viewing) return;
  viewing = true;
  selected = i;
  document.querySelectorAll('#list .res').forEach((c, k) => c.classList.toggle('sel', k === i));
  const lost = () => { viewing = false; viewStatus(LOST); };
  const r = await ask('view', {job: judged, index: i});
  if (!r) { lost(); return; }
  if (r.error) { viewing = false; viewStatus(r.error); return; }
  const t0 = Date.now();
  const poll = async () => {
    const s = await ask('status?job=' + r.job);
    if (!s) { lost(); return; }
    if (s.state === 'running') { viewStatus(s.message + ' ' + Math.round((Date.now() - t0) / 1000) + '秒'); setTimeout(poll, 1000); return; }
    viewing = false;
    if (s.state === 'error') { viewStatus('立体表示を作れませんでした: ' + s.message); return; }
    viewStatus('');
    showResult(s.scene);
  };
  poll();
}
fetch('floor').then(r => r.json()).then(d => {
  F = d;
  cardsFromText(d.items);
  const by = document.getElementById('by');
  for (const p of d.presets) { const o = el('option', p.label); o.value = p.key; by.appendChild(o); }
  by.value = d.preset;
  const notes = document.getElementById('notes');
  notes.appendChild(el('div', d.legend, 'muted'));
  const ul = el('ul');
  for (const n of d.notes) ul.appendChild(el('li', n));
  notes.appendChild(ul);
  go(1);
  startView();
});
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mesh", nargs="?", help="スキャンのOBJ/PLY(--route なら不要)")
    parser.add_argument("--route", action="store_true", help="検証用の合成経路で試す")
    parser.add_argument("--furniture", type=float, nargs=3, metavar=("W", "D", "H"),
                        help="入力欄に最初から入れておく候補の 幅 奥行 高さ(cm)")
    parser.add_argument("--carriers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--seed", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="自由空間の中の1点(既定は出発点の上から選ぶ)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true", help="ブラウザを自動で開かない")
    args = parser.parse_args()
    items_text = DEFAULT_ITEMS
    if args.furniture:
        items_text = "家具, " + ", ".join(f"{x:g}" for x in args.furniture)

    if args.route:
        import mesh_env as M
        import route_env as R
        mesh = M.env_to_mesh(*R.build_route())
        mesh.invert()   # スキャンと同じ「面が自由空間側を向く」向きにする
        view = view_of_mesh(mesh)
    elif args.mesh:
        import scan_ingest as SI
        mesh, info = SI.load_scan_zup(args.mesh)
        view = view_of_scan(args.mesh, info["to_zup"])
        if view is None:
            print("[picker] OBJ ではないので、写真なしの形だけを表示します")
            view = view_of_mesh(mesh)
    else:
        parser.error("mesh を指定する(または --route)")
    app = App(mesh, view, args.carriers, seed=args.seed, items_text=items_text)
    # 受け口は scan_server と同じもの(スキャン1件を登録して開く)。この PC からだけ使う
    import secrets
    import scan_server
    registry = scan_server.Registry(scan_server.DATA_DIR, args.carriers, items_text)
    registry.add_app(app)
    scan_server.serve(registry, secrets.token_urlsafe(12), args.port,
                      open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
