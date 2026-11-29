"""What the Windows installer carries (windows_installer/bundle.py): a pinned Python, the gateway's wheels, and their licences.

The runtime archive does not hold the licence texts of its own libraries, the
native wheels do not hold those of the Rust crates linked into them, and since AHA open now redistributes both, a build must
refuse when a text is missing.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "windows_installer"))
import bundle  # noqa: E402

# ---------------------------------------------------------------------------------------------- the pinned downloads


def test_a_download_with_the_wrong_digest_is_refused_and_not_kept(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"not what was pinned")
    dest = tmp_path / "cache" / "py.tar.gz"
    with pytest.raises(bundle.BundleError, match="sha256"):
        bundle.fetch(source.as_uri(), hashlib.sha256(b"what was pinned").hexdigest(), dest)
    assert not dest.exists() and not list(dest.parent.glob("*"))


def test_a_download_with_the_pinned_digest_is_kept_and_reused(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"pinned bytes")
    digest = hashlib.sha256(b"pinned bytes").hexdigest()
    dest = bundle.fetch(source.as_uri(), digest, tmp_path / "cache" / "py.tar.gz")
    source.unlink()  # the second call must not need the source
    assert bundle.fetch(source.as_uri(), digest, dest).read_bytes() == b"pinned bytes"


def test_a_cached_file_that_was_changed_is_fetched_again(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"pinned bytes")
    dest = tmp_path / "py.tar.gz"
    dest.write_bytes(b"tampered")
    bundle.fetch(source.as_uri(), hashlib.sha256(b"pinned bytes").hexdigest(), dest)
    assert dest.read_bytes() == b"pinned bytes"


def test_both_archives_are_pinned_from_one_release():
    for name, digest in (bundle.RUNTIME_ARCHIVE, bundle.FULL_ARCHIVE):
        assert name.startswith(f"cpython-{bundle.PY_VERSION}+{bundle.PY_RELEASE}-x86_64-pc-windows-msvc-")
        assert len(digest) == 64 and int(digest, 16)
    assert bundle.RUNTIME_ARCHIVE[1] != bundle.FULL_ARCHIVE[1]


# ---------------------------------------------------------------------------------------------- the runtime and its licences


def make_runtime(tmp_path: Path, dlls: list[str]) -> Path:
    runtime = tmp_path / "python"
    (runtime / "DLLs").mkdir(parents=True)
    for name in ["python.exe", "python313.dll", "vcruntime140.dll"]:
        (runtime / name).write_bytes(b"x")
    for name in dlls:
        (runtime / "DLLs" / name).write_bytes(b"x")
    (runtime / "LICENSE.txt").write_text("PSF\n", encoding="utf-8")
    return runtime


def make_licenses(tmp_path: Path, names: list[str]) -> Path:
    folder = tmp_path / "licenses"
    folder.mkdir()
    for name in names:
        (folder / f"LICENSE.{name}.txt").write_text(f"{name} licence\n", encoding="utf-8")
    return folder


ALL = ["bzip2", "cpython", "expat", "libffi", "liblzma", "mpdecimal", "openssl-3", "sqlite", "tcl", "tix", "zlib"]
DLLS = ["libcrypto-3-x64.dll", "libssl-3-x64.dll", "libffi-8.dll", "sqlite3.dll", "tcl86t.dll", "tk86t.dll", "tix84.dll",
        "tcldde14.dll", "tclreg13.dll", "_bz2.pyd", "_lzma.pyd", "pyexpat.pyd", "_decimal.pyd", "_socket.pyd"]


def test_a_runtime_whose_every_library_has_its_licence_passes(tmp_path):
    assert bundle.check_runtime_licenses(make_runtime(tmp_path, DLLS), make_licenses(tmp_path, ALL)) == []


@pytest.mark.parametrize("gone", ["openssl-3", "libffi", "sqlite", "zlib", "expat", "mpdecimal", "cpython"])
def test_a_missing_licence_text_refuses_the_build(tmp_path, gone):
    problems = bundle.check_runtime_licenses(make_runtime(tmp_path, DLLS), make_licenses(tmp_path, [n for n in ALL if n != gone]))
    assert any(f"LICENSE.{gone}.txt" in p for p in problems), problems


def test_a_library_nobody_has_looked_at_refuses_the_build(tmp_path):
    problems = bundle.check_runtime_licenses(make_runtime(tmp_path, [*DLLS, "libnewthing-1.dll"]), make_licenses(tmp_path, ALL))
    assert any("libnewthing-1.dll" in p for p in problems), problems


def test_unpacking_marks_the_runtime_as_the_bundled_one(tmp_path):
    archive = tmp_path / "py.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, data in (("python/python.exe", b"exe"), ("python/Lib/EXTERNALLY-MANAGED", b"[externally-managed]")):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    runtime = bundle.unpack_runtime(archive, tmp_path / "out")
    assert (runtime / "python.exe").read_bytes() == b"exe"
    assert json.loads((runtime / bundle.MARKER).read_text(encoding="utf-8")) == {"python": bundle.PY_VERSION}
    assert not (runtime / "Lib" / "EXTERNALLY-MANAGED").exists()


# ---------------------------------------------------------------------------------------------- the consent screen

PY_LICENSE = """PSF LICENSE
...

Additional Conditions for this Windows binary build
---------------------------------------------------

This program is linked with and uses Microsoft Distributable Code.
you must require
distributors and external end users to agree to terms

- do not alter any notice.

--------------------------------------------------------------------------

This program, "bzip2", ...
"""


def test_the_consent_text_has_our_licence_and_the_microsoft_conditions_word_for_word():
    text = bundle.consent_text("Apache License\nVersion 2.0\n", PY_LICENSE)
    assert text.startswith("Apache License\nVersion 2.0\n")
    assert "you must require\ndistributors and external end users to agree to terms" in text
    assert "- do not alter any notice." in text
    assert "bzip2" not in text  # only that section


def test_no_microsoft_section_means_no_installer():
    with pytest.raises(bundle.BundleError, match="Additional Conditions"):
        bundle.consent_text("Apache\n", "PSF LICENSE only\n")


# ---------------------------------------------------------------------------------------------- the wheels


def test_every_pinned_package_needs_a_wheel_for_windows(tmp_path):
    pins = "fastapi==0.165.0\ncolorama==0.4.6 ; sys_platform == 'win32'\nuvloop==1.0.0 ; sys_platform != 'win32'\npydantic_core==2.50.5\n"
    for name in ("fastapi-0.165.0-py3-none-any.whl", "pydantic_core-2.50.5-cp313-cp313-win_amd64.whl"):
        (tmp_path / name).write_bytes(b"x")
    pins += "httpx2-jsfetch==1.0 ; sys_platform == 'emscripten'\nold-only==1.0 ; python_full_version < '3.13'\n"
    problems = bundle.check_wheels(tmp_path, pins)
    assert len(problems) == 1 and "colorama 0.4.6" in problems[0], problems


def test_a_pip_that_fails_stops_the_build(tmp_path, monkeypatch):
    class Failed:
        returncode, stdout, stderr = 1, "", "ERROR: THESE PACKAGES DO NOT MATCH THE HASHES"

    monkeypatch.setattr(bundle.subprocess, "run", lambda argv, **kwargs: Failed())
    with pytest.raises(bundle.BundleError, match="DO NOT MATCH"):
        bundle.download_wheels(tmp_path / "python.exe", tmp_path / "pins.txt", tmp_path / "wheels")


def make_wheel(folder: Path, components: list[dict]) -> None:
    with zipfile.ZipFile(folder / "native-1.0-cp313-cp313-win_amd64.whl", "w") as zf:
        zf.writestr("native-1.0.dist-info/sboms/native.cyclonedx.json", json.dumps({"components": components}))


CRATES = [
    {"name": "serde", "version": "1.0.0", "purl": "pkg:cargo/serde@1.0.0", "scope": "required"},
    {"name": "native-core", "version": "1.0", "purl": "pkg:cargo/native-core@1.0?download_url=file://.", "scope": "required"},
    {"name": "build-helper", "version": "2.0", "purl": "pkg:cargo/build-helper@2.0", "scope": "excluded"},
    {"name": "openssl", "version": "4.0.3", "purl": "pkg:generic/openssl@4.0.3"},
]


def test_the_linked_in_components_are_those_shipped_not_local_or_build_only(tmp_path):
    make_wheel(tmp_path, CRATES)
    assert bundle.linked_components(tmp_path) == [("cargo", "serde", "1.0.0"), ("generic", "openssl", "4.0.3")]


def test_a_linked_in_component_without_a_notice_refuses_the_build(tmp_path):
    make_wheel(tmp_path, CRATES)
    complete = "== cargo serde 1.0.0\n...\n== generic openssl 4.0.3\n...\n"
    assert bundle.check_notices(tmp_path, complete) == []
    problems = bundle.check_notices(tmp_path, "== cargo serde 0.9.0\n== generic openssl 4.0.3\n")
    assert len(problems) == 1 and "serde 1.0.0" in problems[0], problems


def test_the_committed_notices_have_a_text_under_every_entry():
    """An entry with only a heading would satisfy the coverage check while carrying no licence at all."""
    entries = bundle.notice_entries(bundle.NOTICES.read_text(encoding="utf-8"))
    assert len(entries) > 200
    for head, body in entries.items():
        borrowed = re.findall(r"the same text as .+? under '([^']+)'", body)
        assert all(other in entries for other in borrowed), (head, borrowed)
        assert borrowed or len(body.strip()) >= 200, head


def test_no_gpl_text_is_shipped_as_if_it_applied():
    assert not re.search(r"(?m)^\s*GNU (LESSER )?GENERAL PUBLIC LICENSE\s*$", bundle.NOTICES.read_text(encoding="utf-8"))
