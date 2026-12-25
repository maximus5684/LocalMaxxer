#!/usr/bin/env python3
"""Verify Wave D synthetic fixture against the pinned offline CPU completion oracle."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from generate import build

DEFAULT_ORACLE = (
    Path.home() / ".local/share/localmaxxer-port/references/"
    "llama-b13713-cpu/llama-b13713"
)
FIXTURE_SHA256 = "869a3bd7a41383a054fa8514adcd3642a433102cd6ec554ca10c4cde8a4cc0b2"
PINNED_FILES = {
    "llama-completion": "3b6bb9bc57d086af53a81d1a54bd1c1adc63b72a4cdc70811b2f5cf2c3d88a8a",
    "libllama.so.1": "bcca69dc2bd3a9dbcc244dcba9ce5482a07913f92398e7f22030de8cdf0d5805",
    "libllama-completion-impl.so": "9dc0296e9adff105301b50c1c5e326eb0f3589c7f06c7d1cd624dc5b19c89aa5",
}
LONG_PROMPT = [1, 259, 102, 35, 103, 104, 105, 35, 106, 107, 108]
LONG_GENERATED = [175, 91, 137, 76, 232, 1, 106, 154]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(command, cwd):
    # Avoid ambient llama CLI configuration changing this fixed offline recipe.
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("LLAMA_") and key not in ("LD_PRELOAD", "LD_LIBRARY_PATH")}
    result = subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, timeout=60, check=False)
    require(result.returncode == 0,
            f"{command[0]} exited {result.returncode}: {result.stderr[-4000:]!r}")
    return result


def render(ids):
    # The fixture's byte alphabet has a unique token per byte, plus one merge.
    special = {0: b"<unk>", 1: b"<s>", 2: b"</s>", 259: b"ab"}
    return b"".join(special[token] if token in special else bytes([token - 3])
                    for token in ids)


def case(binary, fixture, prompt, prompt_ids, generated_ids, batch):
    result = run([
        str(binary), "--device", "none", "--fit", "off", "-ngl", "0",
        "-m", str(fixture), "-c", "256", "-t", "1", "-tb", "1",
        "-b", str(batch), "-ub", str(batch), "-n", str(len(generated_ids)),
        "-p", prompt, "--temp", "0", "--seed", "42", "--no-warmup",
        "--verbose-prompt", "-no-cnv", "--color", "off", "--special", "-v",
    ], fixture.parent)
    log = result.stderr.decode("utf-8", errors="replace")
    actual_prompt = [int(token) for token in re.findall(r" I\s+(\d+) -> '", log)]
    require(actual_prompt == prompt_ids, f"prompt token mismatch: {actual_prompt}")
    require("offloaded 0/5 layers to GPU" in log, "missing CPU-only placement evidence")
    require("indexer_score-3' (LIGHTNING_INDEXER)" in log, "missing indexed graph evidence")
    require(re.search(r"prompt eval time = .* /\s+" + str(len(prompt_ids)) + r" tokens", log),
            "missing completed prompt evaluation")
    require(re.search(r"eval time = .* /\s+" + str(len(generated_ids) - 1) + r" runs", log),
            "missing completed incremental evaluation")
    require(result.stdout == render(prompt_ids + generated_ids) + b"\n\n",
            f"greedy output mismatch: {result.stdout!r}")
    print(f"PASS batch={batch} prompt={prompt_ids} generated={generated_ids}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-dir", type=Path, default=DEFAULT_ORACLE)
    args = parser.parse_args()
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        oracle = args.oracle_dir.resolve(strict=True)
        for name, expected in PINNED_FILES.items():
            require(digest((oracle / name).read_bytes()) == expected,
                    f"pinned oracle hash mismatch: {name}")
        binary = oracle / "llama-completion"
        content = build()
        require(digest(content) == FIXTURE_SHA256, "fixture hash mismatch")
        with tempfile.TemporaryDirectory(prefix="nemochonk-parity-", dir="/tmp") as directory:
            fixture = Path(directory) / "fixture.gguf"
            version = run([str(binary), "--version"], fixture.parent)
            require(b"build 13713, commit db5c03862" in version.stdout + version.stderr,
                    "unexpected oracle version")
            fixture.write_bytes(content)
            require(digest(fixture.read_bytes()) == FIXTURE_SHA256, "on-disk fixture hash mismatch")
            case(binary, fixture, "abc def ghi", LONG_PROMPT, LONG_GENERATED, 32)
            case(binary, fixture, "abc def ghi", LONG_PROMPT, LONG_GENERATED, 1)
            case(binary, fixture, "a", [1, 100], [95, 20, 232, 1], 32)
        print("PASS pinned CPU greedy-token oracle (synthetic fixture)")
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
