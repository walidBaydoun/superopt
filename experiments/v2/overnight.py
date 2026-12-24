"""The three tests of README Sections 16.9 to 16.11, one after the other: wide_test.py, dynamic_test.py, rules_test.py.

A test that stops does not keep the next one from starting, and each continues where it was when this is called again. After each test its rows and summary are
committed and pushed, so a night that is cut short loses nothing. The summaries go to the log and are not printed. If the
night is too short, the last test in --order is the one that is cut. The rules test needs the finished circuits of the other two, so it comes last.

  python experiments/v2/overnight.py --workers 4 [--order dynamic,wide,rules] [--push BRANCH]
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
CKPT = os.path.join(ROOT, "experiments", "checkpoints", "v2")
STEPS = [("wide", [["wide_test.py", "--part", "unpack"], ["wide_test.py", "--part", "run", "--seeds", "10"], ["wide_test.py", "--part", "summary"]]),
         ("dynamic", [["dynamic_test.py", "--part", "unpack"], ["dynamic_test.py", "--part", "run", "--seeds", "10"], ["dynamic_test.py", "--part", "summary"]]),
         ("rules", [["rules_test.py", "--part", "run", "--seeds", "3"], ["rules_test.py", "--part", "summary"]])]


def git(*args):
    p = subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True)
    if p.returncode:
        print(f"git {args[0]}: {(p.stdout + p.stderr).strip()[-300:]}", flush=True)
    return p.returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--push", help="branch of origin to push the results to")
    ap.add_argument("--order", default="wide,dynamic,rules", help="the tests to run, in this order")
    a = ap.parse_args()
    steps = dict(STEPS)
    order = a.order.split(",")
    if not set(order) <= set(steps):
        ap.error(f"--order takes {', '.join(steps)}")
    env = {**os.environ, "KEEP_OUTPUTS": os.path.join(CKPT, "kept_outputs"), "PYTHONUTF8": "1"}
    os.makedirs(CKPT, exist_ok=True)
    start = time.time()
    for name in order:
        commands = steps[name]
        with open(os.path.join(CKPT, f"overnight_{name}.log"), "a", encoding="utf-8") as log:
            for script, *args in commands:
                more = ["--workers", str(a.workers)] if "run" in args else []
                code = subprocess.run([sys.executable, os.path.join(HERE, script), *args, *more], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT).returncode
                print(f"{(time.time() - start) / 3600:5.2f} h  {script} {args[1]}: {'done' if code == 0 else f'exit code {code}, see overnight_{name}.log'}", flush=True)
        files = [f for f in (f"experiments/v2/results/{name}_test{end}" for end in (".json", "_rows.jsonl.gz")) if os.path.exists(os.path.join(ROOT, f))]
        if a.push and files and git("add", *files) and git("commit", "-m", f"Results of the {name} test, as run", "--", *files):
            git("push", "origin", f"HEAD:{a.push}")


if __name__ == "__main__":
    main()
