"""Renderer orchestration tests using stubbed subprocesses."""
import subprocess
from pathlib import Path

from latex_service import renderer

PNG = b"\x89PNG\r\n\x1a\nexample"


def test_commands_environment_and_output(monkeypatch):
    calls = []
    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        assert kwargs["env"]["openin_any"] == "p"
        assert "-no-shell-escape" in cmd or cmd[0] == "dvipng"
        if cmd[0] == "dvipng":
            (Path(kwargs["cwd"]) / "frag.png").write_bytes(PNG)
        return 0, ""
    monkeypatch.setattr(renderer, "_run_tex", run)
    assert renderer.texFragmentToPNG("$x$") == (True, PNG)
    assert [c[0][0] for c in calls] == ["latex"] * 4 + ["dvipng"]
    assert all(c[1]["timeout"] <= 30 for c in calls)


def test_compilation_failure_stops(monkeypatch):
    monkeypatch.setattr(renderer, "_run_tex", lambda *a, **kw: (1, "private"))
    assert renderer.texFragmentToPNG("x") == (False, "LaTeX compilation failed")


def test_timeout_is_handled(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 1, output=b"private")
    monkeypatch.setattr(renderer.subprocess, "run", timeout)
    assert renderer.texFragmentToPNG("x")[0] is False


def test_timeout_does_not_return_subprocess_output(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 1, output=b"private")
    monkeypatch.setattr(renderer.subprocess, "run", timeout)
    assert renderer._run_tex(["latex"], cwd=".", env={}, timeout=1) == (None, "")


def test_invalid_png_is_rejected(monkeypatch):
    def run(cmd, **kwargs):
        if cmd[0] == "dvipng":
            (Path(kwargs["cwd"]) / "frag.png").write_bytes(b"not a png")
        return 0, ""
    monkeypatch.setattr(renderer, "_run_tex", run)
    assert renderer.texFragmentToPNG("x") == (False, "Invalid image output")
