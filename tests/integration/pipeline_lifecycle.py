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
                yield proc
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

    def test_guarded_configuration_and_draft_conflicts(self):
        for asynchronous in (False, True):
            name = "edit-" + str(asynchronous)
            with self.subTest(asynchronous=asynchronous), self.server(asynchronous):
                code = 202 if asynchronous else 200
                built = self.request("build", dict(config(name), expected_revision=""), code)
                if asynchronous:
                    self.wait_for(name, state="stopped")
                revision = self.revision(name)
                self.assertEqual(built["config_revision"], revision)
                opts = dict(expected_revision=revision, expected_draft_revision="")
                draft = dict(config(name), template_name="editor")
                saved = self.request("save-config", dict(draft, **opts))
                self.assertTrue(saved["draft_revision"])
                self.request("save-config", dict(config(name), **opts), 409)
                self.request("build", dict(config(name), replace=True, **opts), 409)
                replacement = dict(config(name), replace=True, expected_revision=revision)
                newer = self.request("build", replacement, code)
                if asynchronous:
                    self.wait_for(name, state="stopped")
                stale = self.request("build", replacement, 409)
                self.assertEqual(stale["code"], "revision_conflict")
                self.assertEqual(self.request("get-config?id=" + name), draft)
                details = self.request("get-config?with_revision=1&id=" + name)
                self.assertEqual(details["config_revision"], newer["config_revision"])
                self.assertEqual(details["draft_revision"], saved["draft_revision"])
                final = dict(draft, replace=True, expected_revision=details["config_revision"],
                             expected_draft_revision=details["draft_revision"])
                self.request("build", final, code)
                if asynchronous:
                    self.wait_for(name, state="stopped")
                result = self.request("get-config?with_revision=1&id=" + name)
                self.assertEqual(result["draft_revision"], "")
                self.assertNotIn("expected_revision", result)
                self.assertNotIn("expected_draft_revision", result)

    def test_simultaneous_replacements_have_one_winner(self):
        with self.server():
            self.request("build", config("race"))
            rev = self.revision("race")

            def replace(label):
                body = dict(config("race"), replace=True, template_name=label, expected_revision=rev)
                req = urllib.request.Request(self.base + "build", data=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test"})
                try:
                    with self.client.open(req, timeout=5) as response:
                        return response.code
                except urllib.error.HTTPError as error:
                    error.close()
                    return error.code

            with ThreadPoolExecutor(max_workers=2) as pool:
                codes = list(pool.map(replace, ["a", "b"]))
            self.assertEqual(sorted(codes), [200, 409])
            self.assertEqual(self.request("get-config?id=race")["template_name"], "ab"[codes.index(200)])

    def wait_ready_state(self, expected):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            result = self.request("/health")["recovery"]
            if result["status"] == expected:
                return self.request("/ready", expected=200 if expected == "ready" else 503)
            time.sleep(0.025)
        self.fail(f"expected {expected}, got {result}")

    def test_readiness_after_missing_config_and_repair(self):
        with self.server():
            self.assertEqual(self.wait_ready_state("ready")["status"], "ready")
            self.request("build", config("missing"))
        next((self.state / "pipelines").glob("*.json")).unlink()
        for asynchronous in [False, True]:
            with self.subTest(asynchronous=asynchronous), self.server(asynchronous):
                self.assertEqual(self.request("/health")["status"], "healthy")
                self.assertEqual(self.wait_ready_state("degraded"),
                                 {"status": "degraded", "pending": 0, "failed": 1})
                self.assertEqual(self.request("/health")["recovery"]["failed"], 1)
        with self.server():
            self.request("build", config("missing"))
            self.assertEqual(self.wait_ready_state("ready")["status"], "ready")

    def test_recent_alerts_include_devices_outside_detail_cache(self):
        self.state.mkdir()
        now = int(time.time() * 1000)
        path = self.state / time.strftime("alerts-%Y%m%d.jsonl")
        with path.open("w") as out:
            for i in range(601):
                print(json.dumps({"uid": str(i), "pipeline": "A" if i < 101 else "B",
                                  "ts": now - 601 + i, "type": "intrusion"}), file=out)
        with self.server():
            recent = self.request("../alerts/recent")
            self.assertEqual({k: v["count24h"] for k, v in recent.items()}, {"A": 101, "B": 500})
            self.assertEqual(self.request("../alerts")["total"], 500)
            self.assertEqual(self.request("/health")["alert_storage"], {"ok": True, "errors": 0})
            self.assertEqual(self.request("../metrics")["alert_storage"]["errors"], 0)

    def test_evidence_filter_precedes_pagination(self):
        doc = config("camera")
        doc["graph"]["nodes"].append({"id": "ev", "type": "evidence", "params": {
            "video": {"output_dir": "video"}, "snapshot": {"enabled": True, "output_dir": "snap"},
            "rollover": {"retention_hours": 0},
        }})
        doc["graph"]["edges"].append({"from": "tee", "to": "ev"})
        with self.server():
            self.request("build", doc)
            for folder in ["video", "snap"]:
                (self.root / folder / "camera").mkdir(parents=True, exist_ok=True)
            old = self.root / "snap/camera/person_intrusion_20261228_230000.jpg"
            old.touch()
            os.utime(old, (1000, 1000))
            for i in range(60):
                file = self.root / f"video/camera/fighting_20261229_100000_{i:03}.mp4"
                file.touch()
                os.utime(file, (2000, 2000))
            path = "../evidence/list?pipeline=camera&limit=60"
            first = self.request(path)
            self.assertEqual(first["total"], 61)
            self.assertTrue(first["has_more"])
            self.assertEqual(len(first["files"]), 60)
            self.assertEqual(first["files"], self.request(path)["files"])
            for query in ("&category=snapshot", "&offset=60",
                          "&q=" + urllib.parse.quote("人员入侵"), "&kind=image&to=1000000"):
                result = self.request(path + query)
                self.assertEqual([item["name"] for item in result["files"]], [old.name])
                self.assertFalse(result["has_more"])
            self.assertEqual(self.request(path + "&category=video&kind=image")["total"], 0)
            self.request(path + "&category=invalid", expected=400)
            self.request(path + "&offset=-1", expected=400)
            (self.root / "snap/camera/helmet_20261228_200000.jpg").touch()
            legacy = self.request(path + "&q=" + urllib.parse.quote("未戴安全帽"))
            self.assertEqual(legacy["total"], 1)

    def test_crash_recover_and_concurrent_readers(self):
        name = "restart-test"
        with self.server() as proc:
            self.request("build", config(name))
            self.request("start", {"id": name})
            self.wait_for(name, running=True)
            proc.kill()
            proc.wait(timeout=5)
        with self.server():
            self.wait_for(name, running=True)
            revision = self.revision(name)

            def read_snapshot(_):
                metrics = self.request("../metrics")
                self.assertIn("batch_workers", metrics["inference"])
                self.assertIn("resources", metrics)
                self.assertIn("encoder", metrics)
                self.assertIn(name, metrics["pipelines"])
                self.assertEqual(self.revision(name), revision)
                self.assertEqual(self.request("get-config?deployed=1&id=" + name), config(name))

            with ThreadPoolExecutor(max_workers=6) as pool:
                list(pool.map(read_snapshot, range(24)))
            self.request("stop", {"id": name})
        with self.server():
            self.wait_for(name, running=False)

    def test_evidence_storage_selfcheck(self):
        name = "disk-test"
        doc = config(name)
        doc["graph"]["nodes"].append({"id": "evidence", "type": "evidence", "params": {
            "video": {"output_dir": "recordings"}, "rollover": {"retention_hours": 0},
        }})
        doc["graph"]["edges"].append({"from": "tee", "to": "evidence"})
        with self.server():
            self.request("build", doc)

            def evidence_check():
                checks = self.request("../selfcheck?id=" + name)["checks"]
                return next(row for row in checks if row["key"] == "evidence")

            folder = self.root / "recordings" / name
            folder.mkdir(parents=True, exist_ok=True)
            self.assertEqual(evidence_check()["level"], "warn")
            for i in range(1001):
                (folder / f"clip{i}.mp4").touch()
            report = evidence_check()
            self.assertIn("MiB", report["detail"])
            self.assertIn("部分统计", report["detail"])

    def test_log_rotation(self):
        directory = self.root / "config" / "logging"
        directory.mkdir(parents=True)
        (directory / "logging.json").write_text(json.dumps({
            "max_file_size_mb": 1, "max_files": 2, "async_mode": False,
        }))
        with self.server():
            pass
        active, = (self.root / "logs").glob("ai_stream.*.log")
        for index in range(3):
            active.write_bytes(bytes([index]) * (1024 * 1024))
            with self.server():
                pass
        self.assertLess(active.stat().st_size, 1024 * 1024)
        self.assertEqual(active.with_suffix(".1.log").read_bytes()[0], 2)
        self.assertEqual(active.with_suffix(".2.log").read_bytes()[0], 1)
        self.assertFalse(active.with_suffix(".3.log").exists())

    def test_port_conflict_fails_and_sigterm_exits_cleanly(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            result = subprocess.run([SERVER, "127.0.0.1", str(occupied.getsockname()[1])],
                                    cwd=self.root, timeout=8, stdout=subprocess.DEVNULL,
                                    env=dict(os.environ, AI_STREAM_STATE_DIR=str(self.state)))
            self.assertEqual(result.returncode, 1)
        with self.server() as proc:
            proc.terminate()
            self.assertEqual(proc.wait(timeout=8), 0)

    def test_runtime_inspection(self):
        script = Path(__file__).resolve().parents[2] / "scripts/check_runtime.py"
        with self.server():
            port = urllib.parse.urlsplit(self.base).port
            for token, status in (("test", 0), ("invalid", 1)):
                result = subprocess.run(
                    [sys.executable, script, "--port", str(port), "--storage", self.state, "1",
                     "--min-free-mb", "0"], capture_output=True, text=True, timeout=10,
                    env=dict(os.environ, AI_STREAM_API_TOKEN=token))
                self.assertEqual(result.returncode, status, result)
                data = json.loads(result.stdout)
                self.assertEqual(data["ok"], status == 0)
                self.assertIn("used_mb", data["storage"][0])
                if status:
                    self.assertIn("/api/v1/metrics HTTP 401", data["issues"])

    def test_fixed_log_name_rotation(self):
        directory = self.root / "config" / "logging"
        directory.mkdir(parents=True)
        (directory / "logging.json").write_text(json.dumps({
            "max_file_size_mb": 1, "max_files": 1, "include_date_in_name": False,
        }))
        with self.server():
            pass
        logs = self.root / "logs"
        active = logs / "ai_stream.log"
        self.assertTrue(active.exists())
        for index in (1, 2):
            active.write_bytes(bytes([index]) * (1024 * 1024))
            with self.server():
                pass
        self.assertEqual(sorted(p.name for p in logs.glob("*.log")),
                         ["ai_stream.1.log", "ai_stream.log"])
        self.assertEqual((logs / "ai_stream.1.log").read_bytes()[0], 2)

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
            self.assertEqual(self.wait_ready_state("degraded")["failed"], 1)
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
            self.wait_ready_state("ready")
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
