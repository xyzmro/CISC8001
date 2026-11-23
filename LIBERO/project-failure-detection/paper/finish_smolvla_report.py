"""Watch the actual SmolVLA jobs, then analyse, fill tables and compile the report.

No DP/kNN training or recollection is scheduled. Rerunning this script resumes the
unfinished stages; the manuscript is edited only after the full experiment is ready.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from fdlib.paper.scope import active_seeds
WORKSPACE = PROJECT.parent.parent
DEFAULT_ROOT = WORKSPACE / "result" / "paper_baselines_20261116"
REPORT = WORKSPACE / "CISC8001_Final_Report"


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


def suite_complete(root, suite):
    for seed in active_seeds(root):
        path = root / "episodes" / "paper_baselines" / "smolvla" / suite / f"seed{seed}" / "manifest.json"
        if not path.exists():
            return False
        data = json.loads(path.read_text())
        if data.get("status") != "complete" or len(data.get("episodes", [])) != 920:
            return False
    return True


def watch(root):
    from study_status import status
    state = json.loads((root / "jobs.json").read_text())
    jobs = [job for job in state["jobs"] if job["policy"] == "smolvla"]
    if len(jobs) != 3:
        raise RuntimeError("expected three existing SmolVLA suite jobs")
    processes = {}
    last_progress = 0.0
    while True:
        for job in jobs:
            if suite_complete(root, job["suite"]):
                job["state"] = "complete"
                continue
            if alive(job["pid"]):
                continue
            retries = job.get("restarts", 0)
            if retries >= 2:
                job["state"] = "error"
                write_json(root / "jobs.json", state)
                raise RuntimeError(f"collection repeatedly failed: {job['suite']}; inspect worker log")
            log = (root / "logs" / f"smolvla__{job['suite']}.log").open("a")
            child = subprocess.Popen([sys.executable, str(PROJECT / "paper/run_report_study.py"),
                                      "worker", "--root", str(root), "--policy", "smolvla",
                                      "--suite", job["suite"]],
                                     cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
            log.close()
            processes[job["suite"]] = child
            job.update(pid=child.pid, state="running", restarts=retries + 1)
        state.update(pid=os.getpid(), supervisor_state="smolvla_only")
        write_json(root / "jobs.json", state)
        if time.time() - last_progress >= 60:
            status(root)
            last_progress = time.time()
        for child in processes.values():
            child.poll()
        if all(job["state"] == "complete" for job in jobs):
            return
        time.sleep(15)


def finish(root):
    seeds = active_seeds(root)
    phases_path = root / "completion.json"
    state = json.loads(phases_path.read_text()) if phases_path.exists() else {"stages": {}}
    if state.get("seeds", seeds) != seeds:
        raise RuntimeError("completion stages belong to a different seed selection")
    state["seeds"] = seeds
    common = ["--preset", "paper_baselines", "--policies", "smolvla", "--out-root", str(root),
              "--device", "cuda:0", "--seeds"] + [str(seed) for seed in seeds]

    def run(name, command, cwd=PROJECT):
        if state["stages"].get(name, {}).get("state") == "complete":
            return
        state["stages"][name] = {"state": "running", "started_at": time.time()}
        write_json(phases_path, state)
        with (root / "logs" / f"{name}.log").open("a") as log:
            code = subprocess.call(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        state["stages"][name].update(state="complete" if code == 0 else "error",
                                      exit_code=code, finished_at=time.time())
        write_json(phases_path, state)
        if code:
            raise RuntimeError(f"{name} failed; see {root / 'logs' / (name + '.log')}")

    for name in ("analyze", "ablate"):
        options = ["--skip-existing"] if name == "analyze" else []
        run(name, [sys.executable, "-m", "fdlib.paper.cli", name] + common + options)
    rows = json.loads((root / "aggregate/paper_baselines/ablation.json").read_text())["smolvla"]
    coverage = {(row.get("suite"), row.get("seed")) for row in rows}
    expected = {(suite, seed) for suite in ("libero_spatial", "libero_object", "libero_goal")
                for seed in seeds}
    if coverage != expected:
        raise RuntimeError("ablation did not cover exactly the selected runs")
    run("finalize", [sys.executable, "-m", "fdlib.paper.cli", "finalize"] + common
        + ["--paper-dir", str(root / "paper")])
    run("fill_report", [sys.executable, "-m", "fdlib.paper.report_fill", "--root", str(root),
                        "--report-dir", str(REPORT), "--seeds"] + [str(seed) for seed in seeds])
    env_cache = str(WORKSPACE / ".cache")
    os.environ["XDG_CACHE_HOME"] = env_cache
    run("compile_report", [str(WORKSPACE / ".runtime/tex/tectonic"), "--keep-logs",
                           "--keep-intermediates", "main.tex"], cwd=REPORT)
    destination = root / "report"
    shutil.copytree(REPORT, destination, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.tmp"))
    shutil.copy2(REPORT / "main.pdf", root / "CISC8001_Final_Report_SmolVLA.pdf")
    # The original PDF was backed up before any change.
    shutil.copy2(REPORT / "main.pdf", WORKSPACE / "CISC8001_Final_Report.pdf")
    export_rows = []
    for path in sorted((root / "analysis/paper_baselines").glob("*.json")):
        report = json.loads(path.read_text())
        if report["policy"] != "smolvla" or (report["suite"], report["seed"]) not in expected:
            continue
        for shift, cell in report["cells"].items():
            for signal, item in {**cell["signals"], "ensemble": cell.get("ensemble")}.items():
                if not item:
                    continue
                export_rows.append({"suite": report["suite"], "seed": report["seed"],
                                    "shift": shift, "signal": signal, "n_cal": report["n_cal"],
                                    "n_failure": cell["n_fail"], "n_success_shift": cell["n_succ"],
                                    **{key: item.get(key) for key in
                                       ("auroc", "auprc", "fpr_nom", "fpr_shift", "tpr")}})
    with (root / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(export_rows[0]))
        writer.writeheader()
        writer.writerows(export_rows)
    state.update(state="complete", actual_episodes=920 * len(expected), finished_at=time.time(),
                 pdf=str(root / "CISC8001_Final_Report_SmolVLA.pdf"))
    write_json(phases_path, state)
    from study_status import status
    status(root)
    print("SmolVLA collection, analyses, 20 corresponding table fills and PDF completed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--finish-only", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    try:
        if not args.finish_only:
            watch(root)
        finish(root)
    except Exception as exc:
        write_json(root / "pipeline_error.json", {"error": str(exc), "time": time.time()})
        raise


if __name__ == "__main__":
    main()
