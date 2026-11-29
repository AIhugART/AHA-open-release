"""What the installer carries besides AHA open: a pinned CPython, the gateway's wheels, and the licence texts of both.

Two archives of ONE python-build-standalone release are pinned: the small one is
what runs on the user's machine; the full one is read for `licenses/`, which the small one does not carry.

`python windows_installer/bundle.py notices <wheel folder>` rewrites the licence texts of the code linked statically into the
native wheels (windows_installer/licenses/linked-code.txt). Run it when a build says a notice is missing, and read the diff.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

PY_VERSION = "3.13.14"
PY_RELEASE = "20260610"
BASE_URL = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PY_RELEASE}/"
_STEM = f"cpython-{PY_VERSION}+{PY_RELEASE}-x86_64-pc-windows-msvc-"
# (file name, sha256 from the release's SHA256SUMS). Changing the version means changing both, together.
RUNTIME_ARCHIVE = (_STEM + "install_only_stripped.tar.gz", "2933d50847057b9131ff89578a220b9206c40fd6bc34d0c12afb716bd9bf8fc9")
FULL_ARCHIVE = (_STEM + "pgo-full.tar.zst", "df646d34e8a0b4aca87b8a253053c7e4994ba94fe2aebd9beb74697cc8e7516b")
MARKER = "AHA-BUNDLED.json"  # in the bundled Python's folder: how the program knows this Python is ours to copy for the engines
NOTICES = HERE / "licenses" / "linked-code.txt"


class BundleError(Exception):
    pass


# ---------------------------------------------------------------------------------------------- the pinned downloads


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url: str, sha256: str, dest: Path) -> Path:
    """`dest` holding exactly the pinned bytes: reused when it already does, otherwise downloaded; refused when they differ."""
    if dest.is_file() and _digest(dest) == sha256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.unlink(missing_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=600) as response, part.open("wb") as out:
            shutil.copyfileobj(response, out)
        got = _digest(part)
        if got != sha256:
            raise BundleError(f"{url}: sha256 is {got}, the pin says {sha256}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def unpack_runtime(archive: Path, into: Path) -> Path:
    """`<into>/python`, marked as the bundled Python."""
    with tarfile.open(archive) as tar:
        tar.extractall(into, filter="data")
    runtime = into / "python"
    (runtime / "Lib" / "EXTERNALLY-MANAGED").unlink(missing_ok=True)
    (runtime / MARKER).write_text(json.dumps({"python": PY_VERSION}) + "\n", encoding="utf-8")
    return runtime


def unpack_licenses(full_archive: Path, into: Path) -> Path:
    """`<into>/python/licenses` from the full distribution. Windows' own `tar` reads zstd; Python's tarfile before 3.14 does not."""
    into.mkdir(parents=True, exist_ok=True)
    tar = Path(r"C:\Windows\System32\tar.exe")
    done = subprocess.run([str(tar), "-xf", str(full_archive), "-C", str(into), "python/licenses"], capture_output=True, text=True,
                          check=False)
    if done.returncode or not (into / "python" / "licenses").is_dir():
        raise BundleError(f"could not read the licences of {full_archive.name}: {done.stderr}")
    return into / "python" / "licenses"


# ---------------------------------------------------------------------------------------------- what the runtime must say

# A binary of the runtime -> the licence file(s) of the third-party code it is or holds. Matched by name prefix.
LIBRARIES = {
    "libcrypto": ("openssl-3",), "libssl": ("openssl-3",), "libffi": ("libffi",), "sqlite3": ("sqlite",),
    "tcl": ("tcl",), "tk": ("tcl",), "tix": ("tix",), "_bz2": ("bzip2",), "_lzma": ("liblzma",),
    "pyexpat": ("expat",), "_decimal": ("mpdecimal",),
    # zlib is linked into the interpreter itself
    "python3": ("cpython", "zlib"),
}
MICROSOFT = ("vcruntime", "msvcp")  # their terms are the "Additional Conditions" of the runtime's LICENSE.txt


def check_runtime_licenses(runtime: Path, licenses: Path) -> list[str]:
    """Every third-party library the runtime ships has its licence text; a DLL nobody has looked at is a problem too."""
    problems: list[str] = []
    needed: dict[str, str] = {"cpython": "the interpreter"}
    for binary in [*runtime.glob("*.dll"), *runtime.glob("DLLs/*.dll"), *runtime.glob("DLLs/*.pyd")]:
        name = binary.name.lower()
        hit = next((texts for prefix, texts in LIBRARIES.items() if name.startswith(prefix)), None)
        if hit:
            needed.update({text: binary.name for text in hit})
        elif name.endswith(".dll") and not name.startswith(MICROSOFT):
            problems.append(f"{binary.name} is in the runtime and nobody has said what licence it is under (LIBRARIES in bundle.py)")
    problems += [f"no LICENSE.{text}.txt, needed by {why}" for text, why in sorted(needed.items())
                 if not (licenses / f"LICENSE.{text}.txt").is_file()]
    if not (runtime / "LICENSE.txt").is_file():
        problems.append("the runtime has no LICENSE.txt")
    return problems


def consent_text(own_license: str, python_license: str) -> str:
    """What the installer asks the person to accept: our licence, then Microsoft's redistribution conditions word for word (they
    require end users to agree to them; the owner's decision of 2026-11-29)."""
    heading = "Additional Conditions for this Windows binary build"
    text = python_license.replace("\r\n", "\n")
    start = text.find(heading)
    if start < 0:
        raise BundleError(f"the runtime's LICENSE.txt has no section '{heading}': read it before shipping this runtime")
    rest = text[start:]
    body = rest.index("\n\n")  # past the rule under the heading
    end = re.search(r"\n-{20,}\n", rest[body:])  # the rule that opens the next section
    section = rest[: body + end.start()] if end else rest
    return (own_license.rstrip() + "\n\n" + "=" * 72 + "\nBUNDLED COMPONENTS\n" + "=" * 72 + "\n\n"
            "AHA open's installer includes the Windows build of the Python interpreter. Its licences are installed in the\n"
            "licenses folder. By continuing you also agree to the following.\n\n" + section.strip() + "\n")


# ---------------------------------------------------------------------------------------------- the wheels


def _normal(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _target_environment() -> dict[str, str]:
    """What environment markers see on the user's machine, whatever machine builds."""
    return {"sys_platform": "win32", "platform_system": "Windows", "os_name": "nt", "platform_machine": "AMD64",
            "python_version": PY_VERSION.rsplit(".", 1)[0], "python_full_version": PY_VERSION,
            "implementation_name": "cpython", "platform_python_implementation": "CPython"}


def check_wheels(folder: Path, pins: str) -> list[str]:
    """A wheel in `folder` for every pinned package that applies on Windows."""
    from packaging.markers import Marker  # a build-time tool; the installed program never imports this module

    have = {(_normal(parts[0]), parts[1]) for parts in (w.name.split("-") for w in folder.glob("*.whl"))}
    problems = []
    for line in pins.splitlines():
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)\s*(?:;\s*([^\\]*))?", line.strip())
        if not match:
            continue
        name, version, marker = match.groups()
        if marker and marker.strip() and not Marker(marker.strip()).evaluate(_target_environment()):
            continue
        if (_normal(name), version) not in have:
            problems.append(f"no wheel for {name} {version}")
    return problems


def linked_components(folder: Path) -> list[tuple[str, str, str]]:
    """(kind, name, version) of the code linked into the wheels, as their own SBOMs list it. Left out: crates that live inside the
    package itself (the wheel's licence covers them) and build-only ones (`excluded`)."""
    found: set[tuple[str, str, str]] = set()
    for wheel in folder.glob("*.whl"):
        with zipfile.ZipFile(wheel) as zf:
            for name in zf.namelist():
                if "/sboms/" not in name or not name.endswith(".json"):
                    continue
                for part in json.loads(zf.read(name)).get("components", []):
                    purl = part.get("purl", "")
                    kind = purl.partition(":")[2].partition("/")[0]
                    if kind in ("cargo", "generic") and "download_url=file:" not in purl and part.get("scope") != "excluded":
                        found.add((kind, part["name"], part["version"]))
    return sorted(found)


def notice_entries(text: str) -> dict[str, str]:
    """`== kind name version` headings -> the text under each."""
    parts = re.split(r"(?m)^== (\w+ \S+ \S+)$", text)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def check_notices(folder: Path, notices: str) -> list[str]:
    have = notice_entries(notices)
    return [f"no licence notice for {name} {version} ({kind}); run: python windows_installer/bundle.py notices <wheel folder>"
            for kind, name, version in linked_components(folder) if f"{kind} {name} {version}" not in have]


def download_wheels(python: Path, hashed_pins: Path, dest: Path) -> None:
    """Exactly the files uv.lock names (`--require-hashes`), for the Python that will install them. Wheels only: the user's machine
    must never have to build anything."""
    done = subprocess.run([str(python), "-I", "-m", "pip", "download", "--require-hashes", "--only-binary=:all:", "--no-deps",
                           "--disable-pip-version-check", "-r", str(hashed_pins), "-d", str(dest)],
                          capture_output=True, text=True, check=False)
    if done.returncode:
        raise BundleError("could not download the wheels:\n" + (done.stdout + done.stderr)[-2000:])


def stage(stage_dir: Path, cache: Path, hashed_pins: Path, own_license: Path) -> Path:
    """Fill the installer's input with the runtime (`python.zip`), its licences, the consent text and the wheels. Returns the
    unpacked runtime. Refuses (BundleError) on any wrong download, missing wheel or missing licence text."""
    runtime_archive = fetch(BASE_URL + RUNTIME_ARCHIVE[0].replace("+", "%2B"), RUNTIME_ARCHIVE[1], cache / RUNTIME_ARCHIVE[0])
    full_archive = fetch(BASE_URL + FULL_ARCHIVE[0].replace("+", "%2B"), FULL_ARCHIVE[1], cache / FULL_ARCHIVE[0])
    runtime = unpack_runtime(runtime_archive, stage_dir / "runtime")
    licenses = unpack_licenses(full_archive, stage_dir / "full")
    problems = check_runtime_licenses(runtime, licenses)
    if problems:
        raise BundleError("the runtime's licences are incomplete:\n  " + "\n  ".join(problems))
    shutil.copytree(licenses, stage_dir / "licenses-python")
    shutil.copy2(runtime / "LICENSE.txt", stage_dir / "licenses-python" / "PYTHON-LICENSE.txt")
    consent = consent_text(own_license.read_text(encoding="utf-8"), (runtime / "LICENSE.txt").read_text(encoding="utf-8"))
    (stage_dir / "consent.txt").write_text(consent, encoding="utf-8-sig", newline="\r\n")
    wheels = stage_dir / "wheels"
    download_wheels(runtime / "python.exe", hashed_pins, wheels)
    problems = check_wheels(wheels, hashed_pins.read_text(encoding="utf-8")) + check_notices(wheels, NOTICES.read_text(encoding="utf-8"))
    if problems:
        raise BundleError("the wheels are not complete:\n  " + "\n  ".join(problems))
    # Stored, not deflated: the installer compresses the whole thing once, and better.
    with zipfile.ZipFile(stage_dir / "python.zip", "w", compression=zipfile.ZIP_STORED) as zf:
        for path in sorted(runtime.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                zf.write(path, path.relative_to(runtime).as_posix())
    return runtime


# ---------------------------------------------------------------------------------------------- writing the notices

LICENSE_FILE = re.compile(r"(?i)^[^/]+/((licen[sc]e|copying|notice|copyright|unlicense)[^/]*|licen[sc]es?/[^/]+)$")


def crate_texts(name: str, version: str, cache: Path) -> tuple[str, str, list[tuple[str, str]]]:
    """(declared licence, authors, [(file name, text)]) from the crate as published on crates.io."""
    dest = cache / f"{name}-{version}.crate"
    if not dest.is_file():
        request = urllib.request.Request(f"https://static.crates.io/crates/{name}/{name}-{version}.crate",
                                         headers={"User-Agent": "licence-collector"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        cache.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    texts: list[tuple[str, str]] = []
    declared = authors = ""
    with tarfile.open(fileobj=io.BytesIO(dest.read_bytes()), mode="r:gz") as tar:
        for member in sorted(tar.getmembers(), key=lambda m: m.name):
            if not member.isfile():
                continue
            if member.name == f"{name}-{version}/Cargo.toml":
                manifest = tar.extractfile(member).read().decode("utf-8", "replace")
                match = re.search(r'(?m)^license\s*=\s*"([^"]+)"', manifest)
                declared = match.group(1) if match else ""
                listed = re.search(r"(?ms)^authors\s*=\s*\[(.*?)\]", manifest)
                authors = ", ".join(re.findall(r'"([^"]+)"', listed.group(1))) if listed else ""
            elif LICENSE_FILE.match(member.name):
                texts.append((member.name.split("/", 1)[1], tar.extractfile(member).read().decode("utf-8", "replace")))
    return declared, authors, texts


def write_notices(wheels: Path, cache: Path, dest: Path = NOTICES) -> list[str]:
    """Write one entry per linked-in component. Returns the components for which NO licence file was found (nothing is written
    for those, so the build keeps refusing until a person has dealt with them)."""
    out = ["Code linked statically into the native libraries of the Python packages that AHA open's installer carries, as listed by",
           "each package's own SBOM. Written by windows_installer/bundle.py from the published sources; do not edit by hand.",
           "Source code of a crate: https://crates.io/crates/<name>/<version>",
           "Where a component offers a choice of licences, AHA open uses it under a permissive one; the GPL/LGPL option is not taken.",
           ""]
    seen: dict[str, str] = {}  # a text already printed -> the entry that holds it
    missing: list[str] = []
    for kind, name, version in linked_components(wheels):
        head = f"{kind} {name} {version}"
        if kind == "generic":
            if name != "openssl":
                missing.append(head)
                continue
            out += [f"== {head}",
                    f"OpenSSL {version}, Apache License 2.0. The text is installed as licenses/python/LICENSE.openssl-3.txt.",
                    f"Source: https://github.com/openssl/openssl/releases/tag/openssl-{version}",
                    "Copyright (c) The OpenSSL Project Authors. All Rights Reserved.", ""]
            continue
        declared, authors, texts = crate_texts(name, version, cache)
        if not texts and "Apache-2.0" in declared:
            out += [f"== {head}", f"Declared licence: {declared}",
                    "The published crate has no licence file. AHA open uses it under the Apache License 2.0, one of the licences it",
                    "offers; the full text of that licence is installed as licenses/AHA-open-LICENSE.txt.",
                    f"Authors named by the crate: {authors or 'none named; see the project at the source address'}",
                    f"Source: https://crates.io/crates/{name}/{version}", ""]
            continue
        if not texts:
            missing.append(f"{head} (declares {declared or 'nothing'})")
            continue
        out += [f"== {head}", f"Declared licence: {declared or 'see the files below'}"]
        for file_name, text in texts:
            if " OR " in declared and re.search(r"GNU (LESSER )?GENERAL PUBLIC LICENSE", text[:600]):
                continue  # the option AHA open does not take
            body = text.replace("\r\n", "\n").strip()
            key = hashlib.sha256(body.encode()).hexdigest()
            if key in seen:
                out.append(f"--- {file_name}: the same text as {seen[key]}")
            else:
                seen[key] = f"{file_name} under '{head}'"
                out += [f"--- {file_name}", re.sub(r"(?m)^== ", " == ", body)]  # a text line must not look like a heading
        out.append("")
    dest.write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    return missing


def main(argv: list[str]) -> int:
    if len(argv) != 2 or argv[0] != "notices":
        print(__doc__)
        return 2
    missing = write_notices(Path(argv[1]), HERE.parent / "build" / "crates")
    print(f"wrote {NOTICES}")
    for item in missing:
        print(f"NO LICENCE FILE: {item}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
