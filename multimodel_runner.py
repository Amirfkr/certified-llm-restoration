"""
Capability sweep (C3): run the SAME locked suites across the model ladder by
invoking benchmark.py once per model. Results land in per-model folders and
aggregate into one CSV, so the minimum-capability threshold is read straight
from data. NUMBERS COME FROM THE RUNS.

Examples:
  python3 multimodel_runner.py --net ieee33 --models qwen3:4b,qwen3:8b,qwen3:14b --nothink
  python3 multimodel_runner.py --net ieee33 --models gpt-5.4 \
      --base-url https://api.avalai.ir/v1     # needs AVALAI_API_KEY in env
"""
import argparse
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", default="ieee33")
    ap.add_argument("--models", required=True,
                    help="comma list, e.g. qwen3:4b,qwen3:8b,qwen3:14b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--replan-mode", default="counterexample_guided")
    ap.add_argument("--nothink", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        cmd = [sys.executable, "benchmark.py", "--net", args.net,
               "--model", model, "--base-url", args.base_url,
               "--replan-mode", args.replan_mode]
        if args.nothink:
            cmd.append("--nothink")
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        print(f"\n########## {model} ##########")
        subprocess.run(cmd, check=False)
    subprocess.run([sys.executable, "benchmark.py", "--aggregate"], check=False)


if __name__ == "__main__":
    main()
