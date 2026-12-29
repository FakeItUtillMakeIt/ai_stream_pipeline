"""HTTP lifecycle regression tests. Run via CTest with the CPU server and sample video."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path


def config(name):
    return {"id": name, "graph": {
        "nodes": [
            {"id": "src", "type": "file_source",
             "params": {"url": VIDEO.as_uri(), "loop": True, "realtime": True}},
            {"id": "tee", "type": "frame_tee"},
        ],
        "edges": [{"from": "src", "to": "tee"}],
    }}


class PipelineLifecycle(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.state = self.root / "state"
        self.client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @contextmanager
    def server(self, asynchronous=False, limit=16):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}/api/v1/pipeline/"
        env = dict(os.environ, AI_STREAM_STATE_DIR=str(self.state), AI_STREAM_API_TOKEN="test",
                   AI_STREAM_IMPL_TOKEN="", AI_STREAM_MAX_PIPELINES=str(limit),
                   AI_STREAM_MIN_FREE_GPU_MB="0", OPENBLAS_NUM_THREADS="1")
        args = [str(SERVER), "127.0.0.1", str(port)]
        if asynchronous:
            args.append("--async")
        with subprocess.Popen(args, cwd=self.root, env=env, stdout=subprocess.DEVNULL) as proc:
            try:
                for _ in range(200):
                    self.assertIsNone(proc.poll())
                    try:
                        self.request("list")
                        break
                    except urllib.error.URLError:
                        time.sleep(0.025)
                else:
                    self.fail("server did not start")
                yield
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    self.fail("server shutdown timed out")

    def request(self, action, body=None, expected=200):
        req = urllib.request.Request(urllib.parse.urljoin(self.base, action),
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer test"})
        try:
            response = self.client.open(req, timeout=5)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            data = json.load(response)
            self.assertEqual(response.code, expected, data)
            return data

    def test_resource_history_both_modes(self):
        for asynchronous in [False, True]:
            with self.subTest(asynchronous=asynchronous), self.server(asynchronous=asynchronous):
                api = urllib.parse.urljoin(self.base, "../metrics")
                history = api + "/history"
                with self.assertRaises(urllib.error.HTTPError) as error:
                    self.client.open(history, timeout=5)
                self.assertEqual(error.exception.code, 401)
                error.exception.close()
                for minutes in ("-1", "0", "61", "2x", "999999999999"):
                    self.request(history + "?minutes=" + minutes, expected=400)
                result = self.request(history + "?minutes=1")
                self.assertEqual(result["interval_seconds"], 5)
                self.assertTrue(result["samples"])
                self.assertIn("timestamp_ms", result["samples"][-1])
                self.assertIn("warnings", self.request(api)["resources"])

    def revision(self, name):
        rows = self.request("list")["pipelines"]
        revision = next(row["config_revision"] for row in rows if row["id"] == name)
        self.assertTrue(revision)
        return revision

    def wait_for(self, name, **expected):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                result = self.request("status", {"id": name})
            except AssertionError:
                # 服务开始监听与恢复管道之间可能有短暂的 404。
                result = {}
            if all(result.get(k) == v for k, v in expected.items()):
                return result
            time.sleep(0.025)
        self.fail(f"{name}: expected {expected}, got {result}")

    def test_concurrent_alert_updates_have_one_winner(self):
        self.state.mkdir()
        event = {"uid": "event", "ts": int(time.time() * 1000), "pipeline": "p"}
        (self.state / time.strftime("alerts-%Y%m%d.jsonl")).write_text(json.dumps(event) + "\n")
        with self.server():
            url = urllib.parse.urljoin(self.base, "../alerts/ack")

            def update(status):
                body = {"uid": "event", "proc": status, "expected_proc": "new"}
                req = urllib.request.Request(url, data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test"})
                try:
                    with self.client.open(req, timeout=5) as response:
                        return response.code
                except urllib.error.HTTPError as error:
                    with error:
                        return error.code

            states = ["ack", "resolve"]
            with ThreadPoolExecutor(max_workers=2) as pool:
                codes = list(pool.map(update, states))
            self.assertEqual(sorted(codes), [200, 409])
            stored = json.loads((self.state / "alert_proc.json").read_text())
            self.assertEqual(stored["event"]["proc"], states[codes.index(200)])

    def test_sync_rollback_drafts_and_recovery_admission(self):
        with self.server(limit=2):
            self.request("build", {"id": "empty", "graph": {"nodes": []}}, 400)
            for name in ("camera A", "camera_A"):
                self.request("build", config(name))
                self.request("start", {"id": name})
            for name in ("camera A", "camera_A"):
                saved = self.request("get-config?" + urllib.parse.urlencode({"id": name}))
                self.assertEqual(saved["id"], name)
            revision = self.revision("camera A")
            bad = config("camera A")
            bad["graph"]["edges"][0]["to"] = "missing"
            self.request("build", dict(bad, replace=True), 400)
            self.assertTrue(self.request("status", {"id": "camera A"})["running"])
            self.request("save-config", bad)
            self.assertEqual(self.revision("camera A"), revision)
            self.assertEqual(self.request("get-config?id=camera%20A"), bad)
            self.assertEqual(self.request("get-config?id=camera%20A&deployed=1"), config("camera A"))
        with self.server(limit=1):
            self.wait_for("camera A", running=True)
            self.wait_for("camera_A", running=False)
            self.request("start", {"id": "camera_A"}, 503)

    def test_failed_journal_write_keeps_old_deployment(self):
        with self.server():
            self.request("build", config("p"))
            self.request("start", {"id": "p"})
            log = self.state / "requests.log"
            backup = log.with_suffix(".bak")
            log.rename(backup)
            log.mkdir()
            try:
                candidate = dict(config("p"), replace=True, revision=2)
                self.request("build", candidate, 500)
                self.assertTrue(self.request("status", {"id": "p"})["running"])
                self.assertEqual(self.request("get-config?id=p"), config("p"))
            finally:
                log.rmdir()
                backup.rename(log)
        with self.server():
            self.wait_for("p", running=True)
            self.assertEqual(self.request("get-config?id=p"), config("p"))

    def test_async_replacement_and_retry(self):
        with self.server(asynchronous=True, limit=2):
            for name in ("a", "b"):
                self.request("build", config(name), 202)
                self.request("start", {"id": name}, 202)
                self.wait_for(name, state="running")
            self.request("build", config("extra"), 202)
            self.wait_for("extra", state="load_failed")
            self.request("start", {"id": "extra"}, 409)
            self.request("stop", {"id": "a"}, 202)
            revision = self.revision("b")
            self.request("build", dict(config("b"), replace=True), 202)
            self.wait_for("b", state="stopped")
            self.assertNotEqual(self.revision("b"), revision)
            self.request("start", {"id": "b"}, 202)
            self.wait_for("b", state="running")
            self.request("build", {"id": "b", "graph": {"nodes": []}, "replace": True}, 202)
            result = self.wait_for("b", state="running", running=True)
            self.assertTrue(result["last_error"])
            actions = [json.loads(line)["action"] for line in
                       (self.state / "requests.log").read_text().splitlines()]
            self.assertEqual(actions, ["build", "start", "build", "start", "stop", "build", "start"])
        with self.server(asynchronous=True):
            self.wait_for("b", state="running", running=True)
            self.request("build", dict(config("bad"), optimization={"auto_batch": "bad"}), 202)
            self.assertTrue(self.wait_for("bad", state="load_failed")["last_error"])
            self.request("build", config("bad"), 202)
            self.wait_for("bad", state="stopped")

    def test_flat_config_and_legacy_recovery(self):
        with self.server(asynchronous=True, limit=1):
            self.request("build", dict(config("flat")["graph"], id="flat"), 202)
            self.request("start", {"id": "flat"}, 202)
            self.wait_for("flat", state="running")
            self.assertEqual(self.request("get-config?id=flat"), config("flat"))
        with self.server(asynchronous=True, limit=1):
            self.wait_for("flat", state="running")
        # 旧版保存的扁平文件也必须可恢复，内容 ID 不匹配的配置不得串用。
        path = self.state / "pipelines" / "old.json"
        path.write_text(json.dumps(dict(config("old")["graph"], id="old")))
        with (self.state / "requests.log").open("a") as log:
            for name in ("old", "wrong"):
                print(json.dumps({"id": name, "action": "start", "config": str(path)}), file=log)
        with self.server():
            self.wait_for("old", running=True)
            self.request("get-config?id=wrong", expected=404)
            self.request("status", {"id": "wrong"}, 404)


if __name__ == "__main__":
    SERVER, VIDEO = (Path(arg).resolve() for arg in sys.argv[1:])
    unittest.main(argv=sys.argv[:1])
