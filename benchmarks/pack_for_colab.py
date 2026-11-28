"""Pack clef-turbo + benchmark helper + runner into a single self-contained Colab Python file."""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
SRC_PKG = ROOT / "src" / "clef_turbo"
BENCH_COMMON = ROOT / "benchmarks" / "_common.py"

TEMPLATE = '''"""Auto-generated self-contained Colab runner for clef-turbo ({script_name})."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
import sys

PKG_DIR = Path("/tmp/clef_turbo_pkg")
PAYLOAD_B64 = {payload_repr}


def main() -> None:
    files: dict[str, str] = json.loads(base64.b64decode(PAYLOAD_B64).decode("utf-8"))
    for rel_path, content in files.items():
        dst = PKG_DIR / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{{PKG_DIR}}:{{existing_pp}}" if existing_pp else str(PKG_DIR)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("HF_HOME", "/tmp/clef-hf-cache")
    env.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    cmd = [sys.executable, "-u", str(PKG_DIR / "runner.py"), *sys.argv[1:]]
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
'''


def build_packed_file(script_path: Path, out_path: Path) -> dict[str, int]:
    files: dict[str, str] = {}
    for py_file in sorted(SRC_PKG.glob("*.py")):
        files[f"clef_turbo/{py_file.name}"] = py_file.read_text(encoding="utf-8")
    files["_common.py"] = BENCH_COMMON.read_text(encoding="utf-8")
    files["runner.py"] = script_path.read_text(encoding="utf-8")

    raw_json = json.dumps(files, ensure_ascii=False).encode("utf-8")
    b64 = base64.b64encode(raw_json).decode("ascii")
    rendered = TEMPLATE.format(script_name=script_path.name, payload_repr=repr(b64))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    return {"files": len(files), "bytes": len(rendered)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack clef-turbo + benchmark runner for single-file Colab execution.")
    parser.add_argument("--script", required=True, help="Path to benchmarks/run_*.py script")
    parser.add_argument("--out", required=True, help="Output standalone .py path")
    parser.add_argument("--dry-run-unpack-dir", default="", help="Optional directory to test unpacking all embedded files")
    args = parser.parse_args()

    script_path = Path(args.script).resolve()
    out_path = Path(args.out).resolve()
    stats = build_packed_file(script_path, out_path)
    print(f"Packed {script_path.name} -> {out_path} ({stats['files']} files, {stats['bytes']} bytes)")

    if args.dry_run_unpack_dir:
        test_dir = Path(args.dry_run_unpack_dir).resolve()
        if test_dir.exists():
            shutil.rmtree(test_dir)
        test_dir.mkdir(parents=True, exist_ok=True)
        ns: dict[str, object] = {}
        exec(compile(out_path.read_text(encoding="utf-8"), str(out_path), "exec"), ns)
        payload = json.loads(base64.b64decode(ns["PAYLOAD_B64"]).decode("utf-8"))  # type: ignore[index]
        for rel, content in payload.items():
            dst = test_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
        print(f"Verified dry-run unpack of {len(payload)} files into {test_dir}")


if __name__ == "__main__":
    main()
