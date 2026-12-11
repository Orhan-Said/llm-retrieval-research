"""Record the machine and every pinned version a result depends on.

    python -m lrr.env        # writes results/environment.json
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from lrr import judge, llm
from lrr.corpus import ENCODING, ROOT
from lrr.embed import EMBEDDERS, RERANKER, device
from lrr.retrieval.provenance import code_version

PACKAGES = ("ragas", "langchain", "langchain-core", "langchain-anthropic", "langgraph",
            "langchain-mcp-adapters", "anthropic", "openai", "instructor",
            "sentence-transformers", "torch", "numpy", "scipy", "tiktoken", "lancedb",
            "sqlite-vec", "qdrant-client", "psycopg", "pgvector", "neo4j", "pyyaml")
IMAGES = ("lrr-postgres-1", "lrr-qdrant-1", "lrr-neo4j-1")


def sh(*command: str) -> str:
    """Output of a command, or an empty string when it is missing or fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def container(name: str) -> dict:
    image = sh("docker", "inspect", "--format", "{{.Config.Image}}", name)
    digest = sh("docker", "inspect", "--format", "{{.Image}}", name)
    return {"image": image, "image_id": digest}


def judges_used(folder: Path) -> list[str]:
    """The judge models that have written result files, from the file names
    (`<corpus>__<arm>__r<repeat>__<model>.jsonl`, see lrr.judge)."""
    return sorted({path.stem.rsplit("__", 1)[-1] for path in folder.glob("*.jsonl")})


def collect() -> dict:
    import sqlite3

    return {
        "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "machine": {
            "model": sh("sysctl", "-n", "hw.model") or platform.machine(),
            "chip": sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
            "cores": os.cpu_count(),
            "memory_gb": round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30, 1),
            "os": f"{platform.system()} {platform.release()}",
            "os_version": sh("sw_vers", "-productVersion"),
            "load_average": [round(v, 2) for v in os.getloadavg()],
        },
        "runtime": {"python": sys.version.split()[0], "node": sh("node", "--version"),
                    "uv": sh("uv", "--version"), "docker": sh("docker", "--version"),
                    "sqlite": sqlite3.sqlite_version, "torch_device": device()},
        "docker_vm": {"memory_gb": round(int(sh("docker", "info", "--format", "{{.MemTotal}}")
                                             or 0) / 2**30, 1),
                      "cpus": sh("docker", "info", "--format", "{{.NCPU}}")},
        "packages": {p: version(p) for p in PACKAGES},
        "containers": {name: container(name) for name in IMAGES},
        "models": {
            "embedders": {name: {"hub": hub, "revision": revision}
                          for name, (hub, revision, _) in EMBEDDERS.items()},
            "reranker": {"hub": RERANKER[0], "revision": RERANKER[1]},
            "token_counter": ENCODING,
            # Names come from the modules that call the APIs, so the record cannot
            # drift from what ran.
            "generator": {"model": llm.GENERATOR, "settings": llm.THINKING,
                          "max_tokens": llm.MAX_TOKENS},
            "judge": {"model": judge.JUDGE,
                      "also_used": [m for m in judges_used(judge.OUT) if m != judge.JUDGE]},
        },
        "git_commit": sh("git", "-C", str(ROOT), "rev-parse", "HEAD"),
        # The name the raw rows carry, with '+dirty.' and a digest when src/ or uv.lock
        # has uncommitted changes, which the full hash above does not show.
        "code": code_version(),
    }


def main() -> None:
    path = ROOT / "results" / "environment.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(collect(), indent=2) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
