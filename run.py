"""Repository launcher. All relative data and output paths resolve from repo root."""
import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMANDS = {
    "train-evodg": "training/train_eeg_evo_dual_graph_validation.py",
    "train-baselines": "training/train_loop_validation.py",
    "ablate": "experiments/controlled_ablations/train_EEGEvoDualGraphGRU_controlled_ablation_v2_validation.py",
    "sensitivity": "experiments/sensitivity/train_evodg_sensitivity.py",
    "loss": "experiments/loss_analysis/train_evodg_loss_analysis_validation.py",
    "collect-loss": "experiments/loss_analysis/collect_loss_analysis_results.py",
    "m9": "experiments/graph_evolution/train_evodg_m9_validation.py",
    "event-aligned": "experiments/graph_evolution/analyse_evodg_m9_event_aligned.py",
    "svm": "experiments/sanity_checks/train_bandpower_svm_validation.py",
    "shuffle": "experiments/sanity_checks/train_shuffled_labels_evodg_validation.py",
    "audit-data": "scripts/audit_data.py",
    "benchmark-faced": "faced/benchmark_emt_faced.py",
}

def main():
    p = argparse.ArgumentParser(description=__doc__, epilog="Use python run.py COMMAND --help for command-specific options.")
    p.add_argument("command", choices=COMMANDS)
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        p.print_help()
        return 0
    a = p.parse_args(sys.argv[1:2])
    args = sys.argv[2:]
    if args[:1] == ["--"]:
        args = args[1:]
    script = ROOT / COMMANDS[a.command]
    env = os.environ.copy()
    search = [str(ROOT / "models"), str(ROOT / "training"), str(script.parent)]
    if env.get("PYTHONPATH"):
        search.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(search)
    return subprocess.call([sys.executable, "-u", str(script), *args], cwd=ROOT, env=env)

if __name__ == "__main__":
    raise SystemExit(main())
