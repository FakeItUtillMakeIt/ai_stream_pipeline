#!/usr/bin/env python3
"""Exercise the JP72 deployment script against a local Docker CLI double."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def docker(args):
    db = Path(os.environ["FAKE_DOCKER_DB"])
    state = json.loads(db.read_text())
    assert os.environ["AI_STREAM_API_TOKEN"] not in " ".join(args)
    cmd = args[0]
    target = args[-1]
    if cmd == "info":
        print("{}")
    elif args[:2] == ["image", "inspect"]:
        if target == "missing":
            return 1
        print("sha256:" + target)
    elif args[:2] == ["container", "ls"]:
        for key, row in state.items():
            print(row["name"], key)
    elif args[:2] == ["container", "inspect"]:
        for key, row in state.items():
            if target in (key, row["name"]):
                print({"{{.Id}}": key, "{{.Name}}": "/" + row["name"],
                       '{{ index .Config.Labels "ai-stream.deployment" }}': row["deployment"],
                       '{{ index .Config.Labels "ai-stream.data" }}': row["data"],
                       "{{.State.Running}}": str(row["running"]).lower(),
                       "{{.State.Status}} {{.State.Health.Status}}": "running " + row["health"]
                       if row["running"] else "exited unhealthy"}[args[-2]])
                return 0
        return 1
    elif cmd == "create":
        if target == "sha256:invalid":
            return 1
        assert "--health-cmd" in args and "AI_STREAM_API_TOKEN" in args
        if os.environ.get("AI_STREAM_LOCAL_LOGS") == "0":
            assert "--log-driver" not in args and "--log-opt" not in args
        else:
            assert args[args.index("--log-driver") + 1] == "local"
            assert {args[i + 1] for i, flag in enumerate(args) if flag == "--log-opt"} == {
                "max-size=10m", "max-file=3"}
        probe = shlex.split(args[args.index("--health-cmd") + 1])
        assert probe[:2] == ["python3", "-c"]
        from io import BytesIO
        from unittest.mock import patch
        check = compile(probe[2], "healthcheck", "exec")
        for status in [None, "ready", "starting", "degraded"]:
            data = {"status": "healthy"}
            if status:
                data["recovery"] = {"status": status}
            with patch("urllib.request.build_opener") as opener:
                opener.return_value.open.return_value = BytesIO(json.dumps(data).encode())
                try:
                    exec(check, {})
                except SystemExit as e:
                    assert bool(e.code) == (status in ("starting", "degraded"))
                else:
                    raise AssertionError("health probe must return an exit code")
        labels = dict(arg.split("=", 1) for arg in args if arg.startswith("ai-stream."))
        data = labels["ai-stream.data"]
        for d in ("api_state", "agent_state", "alerts", "logs", "draw_snapshot", "evidence"):
            assert f"{data}/{d}:/opt/ai_stream/{d}" in args
        state[str(len(state))] = dict(
            name=args[args.index("--name") + 1], deployment=labels["ai-stream.deployment"],
            data=data, image=target, running=False,
            health="unhealthy" if target == "sha256:bad" else "healthy")
    elif cmd == "rename":
        assert all(row["name"] != target for row in state.values())
        state[args[-2]]["name"] = target
    elif cmd in ("stop", "start"):
        if cmd == "start" and state[target]["image"] == "sha256:broken":
            return 1
        state[target]["running"] = cmd == "start"
    elif cmd == "update":
        assert state[target]["running"] and "unless-stopped" in args
        state[target]["restart"] = True
    else:
        raise AssertionError(args)
    db.write_text(json.dumps(state))
    return 0


def smoke(root):
    (root / "docker").symlink_to(Path(__file__).resolve())
    db = root / "containers.json"
    db.write_text("{}")
    env = dict(PATH=f"{root}:/usr/bin:/bin", FAKE_DOCKER_DB=str(db),
               AI_STREAM_DATA_DIR=str(root / "persistent data"), AI_STREAM_API_TOKEN="test-token")
    script = Path(__file__).resolve().parents[2] / "docker/deploy-jp72.sh"

    def deploy(image, success, **extra):
        result = subprocess.run([script, image], env={**env, **extra}, capture_output=True,
                                text=True, timeout=15)
        assert (result.returncode == 0) == success, result
        return json.loads(db.read_text())

    for image in ("v1", "v2", "missing", "invalid", "broken", "bad"):
        extra = {"AI_STREAM_LOCAL_LOGS": "0"} if image == "v2" else {}
        state = deploy(image, image in ("v1", "v2"), **extra)
        running = [r for r in state.values() if r["running"]]
        assert len(running) == 1 and running[0]["name"] == "ai_stream"
        assert running[0]["restart"] and running[0]["image"] == (
            "sha256:v1" if image == "v1" else "sha256:v2")
    assert len(state) == 4 and any(".failed-" in r["name"] for r in state.values())
    assert deploy("v3", False, AI_STREAM_DATA_DIR=str(root / "other")) == state
    running[0]["deployment"] = "unmanaged"
    db.write_text(json.dumps(state))
    assert deploy("v3", False) == state
    print("JP72 deployment checks passed")


if __name__ == "__main__":
    if Path(sys.argv[0]).name == "docker":
        sys.exit(docker(sys.argv[1:]))
    with tempfile.TemporaryDirectory() as directory:
        smoke(Path(directory))
