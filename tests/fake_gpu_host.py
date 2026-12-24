"""Stand-ins for the GPU host's docker, rocm-smi and sglang server, so the job scripts run end to end without a GPU.

``install(bin_dir, state_dir)`` writes ``docker`` and ``rocm-smi`` into ``bin_dir``. The docker stand-in starts this
module as the sglang server for ``python3 -m sglang.launch_server`` and runs any other command of a container on the
host. The server answers ``/health`` and ``/generate``: each GSM8K answer is the reference answer of the question or a
wrong number, chosen by a hash of the question and the served path, so a run is reproducible and two checkpoints differ
on some questions. Nothing here is a model: every answer is synthetic.

FAKE_GSM8K_DATA is the GSM8K test file whose reference answers the server knows. FAKE_SGLANG_PROFILES is JSON that maps
a substring of the served path to ``{"wrong": p, "like": other substring, "worse": p, "better": p, "truncated": p}``:
``wrong`` is the share of questions answered wrong, or, with ``like``, the answers are those of that profile with
``worse`` of its right answers made wrong and ``better`` of its wrong ones made right. FAKE_SGLANG_VERSION is the
version the container reports.

    python3 -m tests.fake_gpu_host --bin DIR --state DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve()
DEFAULT_PROFILE = {"wrong": 0.4, "truncated": 0.01}

DOCKER = """#!{python}
import sys
sys.path.insert(0, {root!r})
from tests.fake_gpu_host import docker_main
sys.exit(docker_main(sys.argv[1:], {state!r}))
"""

ROCM_SMI = """#!{python}
import json
print(json.dumps({{f"card{{i}}": {{"GPU use (%)": "0", "GPU Memory Allocated (VRAM%)": "0"}} for i in range(8)}}))
"""


def install(bin_dir: Path, state_dir: Path) -> None:
    bin_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (("docker", DOCKER), ("rocm-smi", ROCM_SMI)):
        path = bin_dir / name
        path.write_text(text.format(python=sys.executable, root=str(HERE.parent.parent), state=str(state_dir)))
        path.chmod(0o755)


def _unit(*parts: str) -> float:
    digest = hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(1 << 48)


def _profiles() -> dict:
    return json.loads(os.environ.get("FAKE_SGLANG_PROFILES") or "{}")


def _profile(served: str, profiles: dict) -> tuple[str, dict]:
    for key, profile in profiles.items():
        if key in served:
            return key, profile
    return "", DEFAULT_PROFILE


def right(served: str, question: str, profiles: dict, depth: int = 0) -> bool:
    """Whether the server named by ``served`` answers ``question`` right."""
    key, profile = _profile(served, profiles)
    if profile.get("like") and depth < 4:
        base = right(profile["like"], question, profiles, depth + 1)
        flip = _unit("flip", key, question) < (profile.get("worse", 0.0) if base else profile.get("better", 0.0))
        return base != flip
    return _unit("base", question) >= profile.get("wrong", DEFAULT_PROFILE["wrong"])


def _answers(path: str) -> dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                item = json.loads(line)
                out[item["question"].strip()] = item["answer"]
    return out


def serve(model_path: str, port: int, host: str = "127.0.0.1") -> None:
    answers = _answers(os.environ["FAKE_GSM8K_DATA"])
    profiles = _profiles()
    truncated = _profile(model_path, profiles)[1].get("truncated", DEFAULT_PROFILE["truncated"])

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code: int, data: dict) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200 if self.path in ("/health", "/get_model_info") else 404, {"model_path": model_path})

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            prompt = request.get("text") or ""
            question = prompt.rsplit("Question:", 1)[-1].rsplit("\nAnswer:", 1)[0].strip()
            reference = answers.get(question)
            if reference is None:
                self._send(400, {"error": "unknown question"})
                return
            label = int(reference.split("####")[-1].strip().replace(",", ""))
            if _unit("truncate", model_path, question) < truncated:
                text, finish, tokens = " Let me think step by step about this problem and", "length", 512
            elif right(model_path, question, profiles):
                text, finish, tokens = f" The answer is {label}.\n\n", "stop", 9
            else:
                wrong = label + 1 + int(_unit("wrong", model_path, question) * 9)
                text, finish, tokens = f" The answer is {wrong}.\n\n", "stop", 9
            self._send(200, {"text": text, "meta_info": {"finish_reason": {"type": finish}, "completion_tokens": tokens}})

    class Server(ThreadingHTTPServer):
        # The client opens up to --parallel connections at once; the default backlog of 5 drops the rest for a second.
        request_queue_size = 512

    Server((host, port), Handler).serve_forever()


def _flag(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def docker_main(args: list[str], state: str) -> int:
    """The docker commands the job scripts use: image inspect, run (detached or not), ps, logs, exec and rm -f."""
    state_dir = Path(state)
    with open(state_dir / "docker.log", "a", encoding="utf-8") as log:
        log.write(" ".join(args) + "\n")
    if args[:2] == ["image", "inspect"]:
        return 0
    if args[:1] == ["ps"]:
        for pid_file in sorted(state_dir.glob("*.pid")):
            if _alive(int(pid_file.read_text())):
                print(pid_file.stem)
        return 0
    if args[:1] == ["logs"]:
        path = state_dir / f"{args[-1]}.log"
        if path.exists():
            sys.stdout.write(path.read_text())
        return 0 if path.exists() else 1
    if args[:1] == ["exec"]:
        if "import sglang" in " ".join(args):
            print(os.environ.get("FAKE_SGLANG_VERSION", "0.0.0-fake"))
            return 0
        return 1
    if args[:2] == ["rm", "-f"]:
        for name in args[2:]:
            pid_file = state_dir / f"{name}.pid"
            if pid_file.exists():
                pid = int(pid_file.read_text())
                if _alive(pid):
                    os.kill(pid, signal.SIGTERM)
                pid_file.unlink()
        return 0
    if args[:1] == ["run"]:
        image = os.environ.get("IMAGE", "")
        command = args[args.index(image) + 1:] if image in args else []
        if "sglang.launch_server" in command:
            name = _flag(args, "--name")
            log_path = state_dir / f"{name}.log"
            with open(log_path, "w") as out:
                proc = subprocess.Popen([sys.executable, str(HERE), "--serve", _flag(command, "--model-path"),
                                         "--port", _flag(command, "--port")], stdout=out, stderr=subprocess.STDOUT,
                                        start_new_session=True, cwd=str(HERE.parent.parent))
            (state_dir / f"{name}.pid").write_text(str(proc.pid))
            _wait_for(int(_flag(command, "--port")))
            print(f"{proc.pid:064x}")
            return 0
        if command:
            os.execvp(command[0], command)
    return 1


def _wait_for(port: int, seconds: float = 10.0) -> None:
    """Until the server listens, so the job's first health check passes and it does not sleep."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().split()[2] != "Z"
    except OSError:
        return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", type=Path, help="write docker and rocm-smi here")
    parser.add_argument("--state", type=Path, help="where the docker stand-in keeps its containers and log")
    parser.add_argument("--serve", metavar="MODEL_PATH", help="run the sglang stand-in for this path")
    parser.add_argument("--port", type=int, default=30000)
    args = parser.parse_args(argv)
    if args.serve:
        serve(args.serve, args.port)
        return 0
    if not (args.bin and args.state):
        parser.error("--bin and --state are needed")
    install(args.bin, args.state)
    print(f"docker and rocm-smi stand-ins written to {args.bin}")
    return 0


if __name__ == "__main__":
    if str(HERE.parent.parent) not in sys.path:
        sys.path.insert(0, str(HERE.parent.parent))
    sys.exit(main())
