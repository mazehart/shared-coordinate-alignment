"""Run an experiment by name: python run.py [--data-root PATH] [--seed N] EXPERIMENT [ARGS]."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from common.paths import CONFIG, DATA_ROOT

COMMANDS = json.loads((CONFIG / "commands.json").read_text())

def main(argv=None):
    parser = argparse.ArgumentParser(prog="run.py", description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT, help="independent experiment data directory")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--list", action="store_true", help="list experiments")
    parser.add_argument("experiment", nargs="?", choices=sorted(COMMANDS))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.list:
        for group in ("preprocessing", "method", "experiments", "baselines", "tools"):
            print(f"{group}/")
            for name, entry in sorted(COMMANDS.items()):
                if entry["module"].split(".")[0] == group:
                    print(f"  {name:26} {entry['module']}")
        return 0
    if args.experiment is None:
        parser.print_help()
        return 0
    spec = COMMANDS[args.experiment]
    data = args.data_root.expanduser().resolve()
    if not data.is_dir():
        parser.error(f"Data root not found: {data}. See docs/data.md.")
    cwd = data / spec["cwd"]
    cwd.mkdir(parents=True, exist_ok=True)
    for name in ("explore7/selected_direct", "explore7/paired_direct",
                 "explore7/profile", "explore7/profile_reference_selected",
                 "explore7/optimal_interference", "explore7/semantic_selected",
                 "explore7/semantic_qwen27b", "explore7/selected_controls_20261225",
                 *(f"explore7/{n}_rep{s}" for n in ("role","interference","semantic") for s in (1,2))):
        (data / "runs" / name).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, SCA_DATA_ROOT=str(data), SCA_SEED=str(args.seed))
    env["PYTHONPATH"] = os.pathsep.join(filter(None,(str(Path(__file__).resolve().parent),env.get("PYTHONPATH"))))
    return subprocess.call([sys.executable, "-m", spec["module"], *args.args], cwd=cwd, env=env)

if __name__ == "__main__":
    sys.exit(main())
