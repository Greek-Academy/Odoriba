"""
スキャンを受け取って判定する、同じ Wi‑Fi の中で使うサーバー。

    cd phase2
    python scan_server.py            # この PC からだけ使う(http://localhost:8001)
    python scan_server.py --lan      # 同じ Wi‑Fi の iPhone からも使う

スマホ(iPhone アプリ)は Scaniverse の zip を POST /scans で送り、返ってきた
番号の画面 /s/<番号>/ を開く。画面は scan_picker と同じもの(出発点・目的地の
ピン → 家具の候補 → 判定 → 表 → 立体で見る)。判定は時間がかかるので、
要求を受けたらすぐジョブ番号を返し、画面が進み具合を問い合わせる。

受け取ったスキャンは、リポジトリの外(既定 ~/OdoribaData/scans/<番号>/)に置く。
スキャンには撮った場所の緯度・経度が入っているので、次の2つで守る:
  - 合言葉: 起動時に作り(data フォルダの token.txt に残す)、全部の要求に
    付けさせる。ヘッダ X-Odoriba-Key か、URL の ?k=(画面を開いたときに
    クッキーに移す)
  - Host ヘッダ: この PC の名前・アドレス以外は断る(よそのサイトから
    名前を付け替えて届く要求を断るため)
立体表示の部品(/vendor/)だけは合言葉なしで配る(公開されているライブラリ)。

計算(掃引・オラクル)は scan_picker.App がそのまま受け持つ。スキャン1つにつき
App を1つ持ち、判定はスキャンごとに1件ずつ動く。
"""

import argparse
import hmac
import json
import re
import secrets
import shutil
import socket
import threading
import traceback
import webbrowser
import zipfile
from http.cookies import SimpleCookie
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

import fetch_viewer
import phase2_lstair as L
import scan_picker as PK

PORT = PK.PORT
DATA_DIR = Path.home() / "OdoribaData" / "scans"
MAX_UPLOAD = 500 * 2 ** 20      # 受け取る zip の上限(家全体のスキャンで約40MB)
SCAN_ID = re.compile(r"^[0-9a-f]{12}$")
COOKIE = "odoriba_k"


class Registry:
    """受け取ったスキャンと、その App(判定ジョブの状態)を持つ。

    スキャンはフォルダに zip のまま残し、App は使われたときに読み込む
    (サーバーを立て直しても、前に受け取ったスキャンの画面を開ける)。
    """

    def __init__(self, data_dir, num_carriers=2, items_text=PK.DEFAULT_ITEMS):
        self.data_dir = Path(data_dir)
        self.num_carriers = num_carriers
        self.items_text = items_text
        self.apps = {}
        self.default = None     # "/" で開く画面(scan_picker から起動したとき)
        self.lock = threading.Lock()

    def add_app(self, app):
        """読み込み済みの App を登録する(scan_picker の起動時の1件)。番号を返す。"""
        sid = secrets.token_hex(6)
        with self.lock:
            self.apps[sid] = app
            if self.default is None:
                self.default = sid
        return sid

    def add_zip(self, src, length):
        """送られてきた zip(長さ length のストリーム)を保存して読み込む。番号を返す。

        読めないものは ValueError(利用者に見せる文)。読めなかったスキャンは残さない。
        """
        if not 0 < length <= MAX_UPLOAD:
            raise ValueError(f"スキャンの大きさが受け付けられる範囲を外れています"
                             f"({MAX_UPLOAD // 2 ** 20}MBまで)")
        sid = secrets.token_hex(6)
        folder = self.data_dir / sid
        folder.mkdir(parents=True)
        try:
            path = folder / "scan.zip"
            with open(path, "wb") as dst:
                left = length
                while left > 0:
                    chunk = src.read(min(left, 1 << 20))
                    if not chunk:
                        raise ValueError("スキャンを最後まで受け取れませんでした")
                    dst.write(chunk)
                    left -= len(chunk)
            if not zipfile.is_zipfile(path):
                raise ValueError("zip ではありません(Scaniverse の書き出しを送ってください)")
            with zipfile.ZipFile(path) as z:
                if not any(n.lower().endswith((".obj", ".ply")) for n in z.namelist()):
                    raise ValueError("zip の中にスキャン(OBJ/PLY)がありません")
            app = self._load(folder)
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        with self.lock:
            self.apps[sid] = app
        return sid

    def get(self, sid):
        """番号の App。無ければ None。保存だけされているスキャンはここで読み込む。"""
        if not SCAN_ID.match(sid or ""):
            return None
        with self.lock:
            app = self.apps.get(sid)
            if app is None and (self.data_dir / sid / "scan.zip").is_file():
                app = self.apps[sid] = self._load(self.data_dir / sid)
        return app

    def _load(self, folder):
        import scan_ingest as SI
        path = folder / "scan.zip"
        try:
            mesh, info = SI.load_scan_zup(str(path))
        except Exception as e:
            raise ValueError(f"スキャンを読み込めませんでした: {e}") from e
        view = PK.view_of_scan(path, info["to_zup"]) or PK.view_of_mesh(mesh)
        return PK.App(mesh, view, self.num_carriers, items_text=self.items_text)


def load_token(data_dir):
    """合言葉を data フォルダから読む。無ければ作って残す(立て直しても変わらない)。"""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    f = data_dir / "token.txt"
    if f.is_file() and f.read_text(encoding="utf-8").strip():
        return f.read_text(encoding="utf-8").strip()
    token = secrets.token_urlsafe(12)
    f.write_text(token, encoding="utf-8")
    return token


def lan_address():
    """同じ Wi‑Fi から届く、この PC のアドレス(分からなければ None)。"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))   # 実際には送らない。出ていく口のアドレスを知るだけ
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def allowed_hosts(lan):
    hosts = {"localhost", "127.0.0.1"}
    if lan:
        hosts.add(socket.gethostname().lower())
        addr = lan_address()
        if addr:
            hosts.add(addr)
    return hosts


def make_handler(registry, token, hosts):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        # ---- 返す ----
        def _send(self, data, ctype, code=200, headers=()):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                       "application/json; charset=utf-8", code)

        def _redirect(self, to):
            self.send_response(302)
            self.send_header("Location", to)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _file(self, folder, url_path, types):
            """folder の直下にある、決めた種類のファイルだけを配る。"""
            name = PK.plain_name(unquote(url_path))
            f = Path(folder) / name if name else None
            ctype = types.get(f.suffix.lower()) if f else None
            if ctype is None or not f.is_file():
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(f.stat().st_size))
            self.end_headers()
            with open(f, "rb") as src:
                shutil.copyfileobj(src, self.wfile)

        # ---- 確かめる ----
        def _host_ok(self):
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
            return host in hosts

        def _given_key(self, query):
            """要求に付いてきた合言葉と、それが URL から来たか。"""
            key = self.headers.get("X-Odoriba-Key")
            if key:
                return key, False
            if "k" in query:
                return query["k"][0], True
            jar = SimpleCookie(self.headers.get("Cookie") or "")
            return (jar[COOKIE].value if COOKIE in jar else ""), False

        def _gate(self, query):
            """Host と合言葉を確かめる。通せなければ断って False。
            URL の ?k= で通ったら True と一緒にクッキーを付ける印を返す。"""
            if not self._host_ok():
                self.send_error(403, "unknown host")
                return False, False
            key, from_url = self._given_key(query)
            if not hmac.compare_digest(key.encode(), token.encode()):
                self._json({"error": "合言葉が違います(アプリの設定を確かめてください)"}, 403)
                return False, False
            return True, from_url

        def _page(self, set_cookie):
            headers = []
            if set_cookie:
                headers.append(("Set-Cookie",
                                f"{COOKIE}={token}; Path=/; HttpOnly; SameSite=Strict"))
            self._send(PK.PAGE.encode("utf-8"), "text/html; charset=utf-8", headers=headers)

        def _split(self):
            """パスを (スキャンの App, 番号, 残り) にする。/s/<番号>/ の外なら (None, None, パス)。"""
            u = urlparse(self.path)
            parts = u.path.split("/", 3)    # ["", "s", 番号, 残り]
            if len(parts) >= 3 and parts[1] == "s":
                sid = parts[2]
                return registry.get(sid), sid, ("/" + parts[3]) if len(parts) == 4 else None
            return None, None, u.path

        # ---- GET / POST ----
        def do_GET(self):
            u = urlparse(self.path)
            query = parse_qs(u.query)
            if u.path.startswith("/vendor/"):
                if not self._host_ok():
                    self.send_error(403, "unknown host")
                    return
                self._file(fetch_viewer.VENDOR_DIR, u.path, PK.VENDOR_TYPES)
                return
            ok, from_url = self._gate(query)
            if not ok:
                return
            if u.path == "/":
                if registry.default:
                    self._redirect(f"/s/{registry.default}/")
                else:
                    self._send("スキャンがまだありません。アプリから送ってください。".encode("utf-8"),
                               "text/plain; charset=utf-8")
                return
            try:
                app, sid, rest = self._split()
            except ValueError as e:
                self._json({"error": str(e)}, 500)
                return
            if app is None:
                self.send_error(404)
            elif rest is None:
                self._redirect(f"/s/{sid}/")
            elif rest == "/":
                self._page(from_url)
            elif rest.startswith("/scan/"):
                self._file(app.view["dir"], rest, PK.VIEW_TYPES)
            elif rest == "/floor":
                self._json(app.floor_json())
            elif rest == "/status":
                job = query.get("job", [""])[0]
                self._json(app.jobs.get(job, {"state": "error", "message": "不明なジョブ"}))
            else:
                self.send_error(404)

        def do_POST(self):
            u = urlparse(self.path)
            ok, _ = self._gate(parse_qs(u.query))
            if not ok:
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if u.path == "/scans":
                try:
                    sid = registry.add_zip(self.rfile, length)
                except ValueError as e:
                    self._json({"error": str(e)}, 400)
                    return
                except Exception:
                    traceback.print_exc()
                    self._json({"error": "スキャンを受け取れませんでした"}, 500)
                    return
                self._json({"id": sid, "url": f"/s/{sid}/"})
                return
            try:
                app, _, rest = self._split()
            except ValueError as e:
                self._json({"error": str(e)}, 500)
                return
            if app is None or rest not in ("/judge", "/view"):
                self.send_error(404)
                return
            if length > 1 << 20:
                self._json({"error": "要求が大きすぎます"}, 400)
                return
            try:
                body = json.loads(self.rfile.read(length))
            except (TypeError, ValueError):
                body = None
            if not isinstance(body, dict):
                self._json({"error": "要求が読めませんでした"})
                return
            self._json(judge_request(app, rest, body))

    return Handler


def judge_request(app, rest, body):
    """/judge と /view の中身。返す JSON(ジョブ番号かエラー文)。"""
    if rest == "/view":
        job = body.get("job")
        job, error = app.submit_view(job if isinstance(job, str) else None, body.get("index"))
        return {"error": error} if error else {"job": job}
    items, error = PK.read_candidates(str(body.get("items", "")))
    carried_by = body.get("carried_by") or app.default_preset
    if error is None and not (isinstance(carried_by, str) and carried_by in L.CARRIER_PRESETS):
        error = "誰が運ぶかの指定が正しくありません"
    start, goal = PK.read_point(body.get("start")), PK.read_point(body.get("goal"))
    if error is None and (start is None or goal is None):
        error = "出発点と目的地の両方を置いてください"
    if error:
        return {"error": error}
    return {"job": app.submit(start, goal, items, carried_by)}


def serve(registry, token, port=PORT, lan=False, open_browser=False, ready=None):
    """サーバーを動かす(Ctrl+Cで終わる)。ready を渡すと、立ち上がったら (サーバー) を渡して呼ぶ。"""
    if fetch_viewer.missing():
        print("[server] 立体表示の部品がありません。先に python fetch_viewer.py を実行してください")
    srv = ThreadingHTTPServer(("0.0.0.0" if lan else "127.0.0.1", port),
                              make_handler(registry, token, allowed_hosts(lan)))
    port = srv.server_address[1]
    local = f"http://localhost:{port}/?k={token}"
    print(f"[server] {local} で起動しました(Ctrl+Cで終了)")
    if lan:
        addr = lan_address()
        if addr:
            print(f"[server] iPhone のアプリには  住所 http://{addr}:{port}  合言葉 {token}  を設定する")
    if open_browser:
        webbrowser.open(local)
    if ready:
        ready(srv)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lan", action="store_true",
                        help="同じ Wi‑Fi の端末からも受け付ける(既定はこの PC からだけ)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--data-dir", default=str(DATA_DIR),
                        help="受け取ったスキャンと合言葉を置くフォルダ(リポジトリの外にする)")
    parser.add_argument("--carriers", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    registry = Registry(args.data_dir, args.carriers)
    serve(registry, load_token(args.data_dir), args.port, lan=args.lan)


if __name__ == "__main__":
    main()
