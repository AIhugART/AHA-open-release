"""A model's engine (its worker environment) is either complete or not there.

Root cause this guards: `worker_python` only looked for `python.exe`, which `uv venv` creates BEFORE the packages. A setup cut off by a
lost connection or a Cancel left a model that said "ready", could not run a single job, and was never offered a new setup.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from aha_open import catalog, install
from aha_open.config import Config, ModelConfig

SCRIPTS = Path("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """No developer `.venv` next to the worker sources: only the environment in the data folder can count."""
    workers = tmp_path / "src"
    for family in ("qwen_image", "minimax_h3"):
        (workers / family).mkdir(parents=True)
        (workers / family / "worker.py").write_text("")
        (workers / family / "pyproject.toml").write_text("")
    monkeypatch.setattr(catalog, "WORKERS_DIR", workers)
    monkeypatch.setattr(install, "WORKERS_DIR", workers)
    monkeypatch.setattr(install, "uv_executable", lambda: "uv")
    return Config(data_dir=tmp_path / "data", models=[])


def fake_uv(monkeypatch, fail_at: str | None):
    """`uv venv` leaves a python behind, as the real one does; `fail_at` names the step that ends with an error."""

    def run(cmd, **_):
        if cmd[1] == "venv":
            python = Path(cmd[-1]) / SCRIPTS
            python.parent.mkdir(parents=True)  # refuses an existing folder, as `uv venv` does
            python.write_text("")
        return subprocess.CompletedProcess(cmd, 1 if cmd[1] == fail_at else 0)

    monkeypatch.setattr(install.subprocess, "run", run)


MC = ModelConfig(id="qwen-image-2.1", worker="qwen_image", variant="int8")


def test_a_setup_that_failed_half_way_does_not_count_and_can_be_run_again(cfg, monkeypatch):
    fake_uv(monkeypatch, fail_at="sync")
    assert install._make_worker_env(cfg, "qwen_image") != 0
    assert (cfg.data_dir / "workers" / "qwen_image" / "venv" / SCRIPTS).exists()  # the half environment is there ...
    assert catalog.worker_python(cfg, MC) is None  # ... and does not count

    fake_uv(monkeypatch, fail_at=None)  # the second try starts over (the fake refuses to create over an existing folder)
    assert install._make_worker_env(cfg, "qwen_image") == 0
    assert catalog.worker_python(cfg, MC) is not None


def bundled_python(tmp_path, monkeypatch, marked: bool = True) -> Path:
    """The folder the gateway's own environment was made from, as the Windows installer lays it out."""
    home = tmp_path / "program" / "python"
    (home / "Lib").mkdir(parents=True)
    (home / "python.exe").write_text("interpreter")
    (home / "Lib" / "os.py").write_text("stdlib")
    if marked:
        (home / install.BUNDLED_MARKER).write_text('{"python": "3.13.14"}')
    monkeypatch.setattr(install.sys, "base_prefix", str(home))
    return home


def uv_calls(monkeypatch) -> list[list[str]]:
    calls: list[list[str]] = []
    fake_uv(monkeypatch, fail_at=None)
    fake = install.subprocess.run
    monkeypatch.setattr(install.subprocess, "run", lambda cmd, **kw: (calls.append([str(c) for c in cmd]), fake(cmd, **kw))[1])
    return calls


def test_an_engine_is_built_on_its_own_copy_of_the_bundled_python(cfg, tmp_path, monkeypatch):
    """Root cause it guards: an environment is a thin layer over its base Python. Pointed into the program folder, uninstalling
    (which promises to keep the data) leaves engines that exist and cannot start."""
    home = bundled_python(tmp_path, monkeypatch)
    calls = uv_calls(monkeypatch)
    assert install._make_worker_env(cfg, "qwen_image") == 0
    own = cfg.data_dir / "python" / "3.13.14"
    assert (own / "python.exe").read_text() == "interpreter" and (own / "Lib" / "os.py").is_file()
    venv = next(c for c in calls if c[1] == "venv")
    assert venv[venv.index("--python") + 1] == str(own / "python.exe")
    assert not any(str(home) in part for call in calls for part in call)


def test_without_the_bundled_python_uv_finds_one_as_before(cfg, tmp_path, monkeypatch):
    bundled_python(tmp_path, monkeypatch, marked=False)
    calls = uv_calls(monkeypatch)
    assert install._make_worker_env(cfg, "qwen_image") == 0
    venv = next(c for c in calls if c[1] == "venv")
    assert venv[venv.index("--python") + 1] == "3.13" and not (cfg.data_dir / "python").exists()


def test_a_copy_that_was_cut_off_is_made_again_not_used(cfg, tmp_path, monkeypatch):
    bundled_python(tmp_path, monkeypatch)
    uv_calls(monkeypatch)
    real = install.shutil.copytree

    def cut_off(source, dest, **kwargs):
        Path(dest).mkdir(parents=True)
        (Path(dest) / "python.exe").write_text("half")
        raise OSError("No space left on device")

    monkeypatch.setattr(install.shutil, "copytree", cut_off)
    assert install._make_worker_env(cfg, "qwen_image") != 0
    assert not (cfg.data_dir / "python" / "3.13.14").exists()
    assert catalog.worker_python(cfg, MC) is None
    monkeypatch.setattr(install.shutil, "copytree", real)
    assert install._make_worker_env(cfg, "qwen_image") == 0
    assert (cfg.data_dir / "python" / "3.13.14" / "python.exe").read_text() == "interpreter"


def test_the_marker_the_program_looks_for_is_the_one_the_installer_writes():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "windows_installer"))
    import bundle

    assert install.BUNDLED_MARKER == bundle.MARKER


def test_an_environment_built_by_an_earlier_version_still_counts(cfg):
    python = cfg.data_dir / "workers" / "qwen_image" / "venv" / SCRIPTS
    python.parent.mkdir(parents=True)
    python.write_text("")
    assert catalog.worker_python(cfg, MC) == python


def test_the_reason_names_what_to_do_when_the_weights_are_here_and_the_engine_is_not(cfg):
    spec = catalog.CATALOG["qwen-image-2.1"]
    weights = cfg.data_dir / "models" / "qwen-image-2.1" / "int8"
    for name in ("model_index.json", *spec.required_files):
        (weights / name).parent.mkdir(parents=True, exist_ok=True)
        (weights / name).write_text("{}")
    state, detail = catalog.model_state(cfg, MC, spec)
    assert state == "not_installed"
    assert "engine is not set up" in detail and "Installed Models" in detail
