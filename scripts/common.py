"""Small helpers shared by every script: config, seeds, unit IDs, git commit."""
import functools
import hashlib
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent  # the study folder


def load_config(path=ROOT / "config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


@functools.cache
def _master_seed() -> int:
    return load_config()["seeds"]["master"]  # read once, not once per answer


def unit_seed(unit_id: str, master: int | None = None) -> int:
    """Deterministic 63-bit seed for one unit of work (model, arm, prompt, sample).

    The same unit ID always gets the same seed, so a restarted job redraws the
    same random numbers for the units it has not finished yet. The master seed
    comes from config.yaml (seeds: master), so there is only one place to set it.
    """
    if master is None:
        master = _master_seed()
    digest = hashlib.sha256(f"{master}:{unit_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & (2**63 - 1)


def git_commit() -> str:
    """Current commit hash of the study repo, with '+dirty' if files changed since."""
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"]) != 0
        return sha + ("+dirty" if dirty else "")
    except subprocess.CalledProcessError:
        return "no-commit"


def text_hash(text: str) -> str:
    """Short sha256 of a string, e.g. a chat template."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]
