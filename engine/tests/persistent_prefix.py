"""Opt-in single-GPU test. Pass the engine executable and model flags after the script.

Use a Qwen4 text profile with at least 66K context, INT8 KV and no batch slots.
Run with a process timeout. Each engine has ample RAM for the entire conversation.
"""
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def run(cmd, prompt, log):
    # One prompt per engine. Nothing needs to be parked to fit another request.
    request = "GEN 4 temperature=0 " + ",".join(map(str, prompt)) + "\nQUIT\n"
    with log.open("w") as stderr:
        result = subprocess.run(cmd, input=request, stdout=subprocess.PIPE, stderr=stderr,
                                text=True, timeout=240, check=True)
    lines = result.stdout.splitlines()
    if not any(s.startswith("DONE ") for s in lines):
        raise RuntimeError(f"no completion: {lines[-4:]}\n{log.read_text()[-800:]}")
    resume, = [int(s.split()[1]) for s in lines if s.startswith("RESUME ")]
    tokens = [int(s.split()[1]) for s in lines if s.startswith("T ")]
    if not tokens:
        raise RuntimeError("no output tokens")
    return resume, tokens


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: persistent_prefix.py ENGINE MODEL_FLAGS...")
    grid = 32768
    prompt = random.Random(567).choices(range(1000, 20000), k=2 * grid + 464)
    with tempfile.TemporaryDirectory(prefix="strata-prefix-") as tmp:
        root = Path(tmp)
        cmd = [*sys.argv[1:], "--serve", "--prefix-cache-dir", str(root / "store"),
               "--conversation-cache-mib", "4096", "--conversation-spill-mib", "0",
               "--prefix-min-gain-ms", "0"]
        cold, expected = run(cmd + ["--prefix-cache-mib", "2048"], prompt, root / "cold.log")
        if "budget 2048 MiB" not in (root / "cold.log").read_text():
            raise RuntimeError("explicit prefix budget missing with spill disabled")
        commits = re.findall(r"strata prefix: committed (\d+) tokens, kv=(\d+)",
                             (root / "cold.log").read_text())
        if [int(end) for end, _ in commits] != [grid, 2 * grid]:
            raise RuntimeError(f"missing or duplicate checkpoints {commits}")
        # A draft may patch its last page. A second full snapshot would be twice as large.
        if not 0 < int(commits[1][1]) <= int(commits[0][1]) * 1.05:
            raise RuntimeError(f"expected a single appended KV chunk {commits}")
        warm, actual = run(cmd, prompt, root / "warm.log")
        if "budget 65536 MiB" not in (root / "warm.log").read_text():
            raise RuntimeError("default prefix budget missing with spill disabled")
        disabled, _ = run(cmd + ["--prefix-cache-mib", "0"], prompt[:grid + 1], root / "disabled.log")
        edit, _ = run(cmd, prompt[:45000] + [42], root / "edit.log")
        skip, _ = run(cmd + ["--prefix-min-gain-ms", "60000"], prompt, root / "skip.log")
        hits = cold, warm, edit, skip, disabled
        if hits != (0, 2 * grid, grid, 0, 0):
            for path in root.glob("*.log"):
                print(path.name, [s for s in path.read_text().splitlines()
                                  if "prefix:" in s or "SSD tier" in s or "read-cost" in s])
            raise RuntimeError(f"unexpected reused lengths {hits}")
        if any("strata prefix: committed" in (root / f"{phase}.log").read_text()
               for phase in ("warm", "edit", "skip", "disabled")):
            raise RuntimeError("a repeated prefix was written again")
        if actual != expected:
            raise RuntimeError(f"greedy continuation changed: {expected} -> {actual}")
        print("Persistent prefix smoke passed", hits, actual)


if __name__ == "__main__":
    main()
