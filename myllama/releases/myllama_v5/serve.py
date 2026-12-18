"""Start the frozen F0 baseline (HQPC sparse 19-grid H4 exact, Fixed1024) and its matching runtime."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
MANIFEST = json.loads((HERE / "manifest.json").read_text())


def main():
    default = MANIFEST["default"]
    parser = argparse.ArgumentParser(description="Start myllama_v5 (F0 baseline: HQPC H4 exact, Fixed1024)")
    parser.add_argument("--slots", type=int, default=default["P"], choices=range(2, 9), metavar="P")
    parser.add_argument("--profile", type=Path, default=HERE/"profiles/default.profile")
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument("--dry-run", action="store_true", help="print the llama-server command")
    diagnostics.add_argument("--print-config", action="store_true", help="print the effective launch configuration")
    parser.add_argument("--release-version", "--version", action="version", version=MANIFEST["release"])
    opt, extra = parser.parse_known_args()
    try:
        tag, reserve, window, context, batch = opt.profile.read_text().splitlines()[0].split()
        reserve, window, context, batch = map(int, (reserve, window, context, batch))
    except (OSError, IndexError, ValueError) as exc:
        parser.error(f"invalid rolling profile {opt.profile}: {exc}")
    if tag != "rolling-v1" or reserve != 4096 or not 3 <= window <= 8 or context % 256 or not 1024 <= batch <= context:
        parser.error("F0 baseline requires a rolling-v1 profile with reserve 4096, window 3–8 and valid context/batch")
    if not default["Q"] <= opt.slots <= window:
        parser.error(f"require {default['Q']} <= slots <= profile window ({window})")
    protected = {"--mode", "--lookahead", "--ready", "-c", "--ctx-size", "--ctx-size-per-seq",
                 "-b", "--batch-size", "-ub", "--ubatch-size", "--rpc-prefill-window",
                 "--rpc-prefill-schedule", "--spec-type"}
    conflict = next((arg for arg in extra if arg.split("=", 1)[0] in protected), None)
    if conflict:
        parser.error(f"{conflict} conflicts with the frozen release; set shape using --profile")
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MYLLAMA_ROLL_", "MYLLAMA_V4_", "MYLLAMA_UNIFIED_", "MYLLAMA_PREFILL_"))}
    env.pop("GGML_PIPELINE_SERIAL", None)
    launch = dict(
        MYLLAMA_MTP="0", MYLLAMA_ROLL_PROFILE=str(opt.profile.resolve()),
        MYLLAMA_ROLL_H=str(default["H"]), MYLLAMA_ROLL_Q=str(default["Q"]),
        MYLLAMA_UNIFIED_MODE="rolling", MYLLAMA_UNIFIED_P=str(opt.slots),
        MYLLAMA_B2_COST=str(HERE/"profiles/m1-robust.cost"), MYLLAMA_B2_MAXC="4096",
        HQPC_TIMING_MODE="observed", PHASE5_RULE="hq 4096 256 0.75 0 0 0 0 grid=19 exact=0",
        DQ_MODE="fixed", PHASE4_RECLAIM="stock", GGML_RPC_BUFFER_MAX_MIB="512",
        MOE_MMQ_IQ3_GATE_J="32",
    )
    env.update(launch)
    base = str(HERE/"serve-base.sh")
    args = ["--ctx-size", str(context), "--batch-size", str(batch), "--ubatch-size", str(reserve),
            "--rpc-prefill-window", str(window), *extra]
    if opt.dry_run or opt.print_config:
        command = shlex.split(subprocess.check_output([base, "--dry-run", *args], text=True, env=env))
        if opt.print_config:
            print(json.dumps({"release": MANIFEST["release"], "planner": default["chunk_scheduler"],
                              "H": default["H"], "beam": default["beam"], "reference": default["reference"],
                              "P": opt.slots, "Q": default["Q"], "reserve": reserve,
                              "context": context, "batch": batch, "environment": launch, "command": command}, indent=2))
        else:
            print(shlex.join(command))
        return
    os.execve(base, [base, *args], env)


if __name__ == "__main__":
    main()
