"""Resumable DP / kNN-BC / SmolVLA report experiment (real LIBERO rollouts).

Run via the cisc8001 environment. Each worker owns one suite; raw episodes are
committed individually. No smoke results or historical numbers are inputs.
"""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from fdlib.paper.protocol import get_preset
from fdlib.paper.scope import active_seeds

WORKSPACE = Path(__file__).resolve().parents[3]
PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = WORKSPACE / "result" / "paper_baselines_20261116"


def protocol(root):
    return get_preset("paper_baselines", out_root=str(Path(root).resolve()))


def worker(args):
    from fdlib.paper.experiment import prepare_libero_paths
    from fdlib.paper.collect import collect_all
    proto = protocol(args.root)
    acceleration = Path(args.root) / "runtime_acceleration.json"
    if args.policy == "smolvla" and acceleration.exists():
        settings = json.loads(acceleration.read_text())
        if settings.get("backend") == "cuda_graph_exact_operation_replay":
            os.environ["SMOLVLA_CUDA_REPLAY"] = "1"
    prepare_libero_paths(proto.root)
    if args.policy == "dp":
        from fdlib.paper.train import train_policy
        ckpt = proto.ckpt_dir / f"dp__{args.suite}__proprio.pt"
        if not ckpt.exists():
            train_policy("dp", args.suite, proto.task_ids(args.suite), proto.root,
                         epochs=40, demos_per_task=50, horizon=8, max_steps=300,
                         device="cuda:0", seed=0, cond_mode="proprio")
    manifests = collect_all(proto, policies=[args.policy], suites=[args.suite],
                            seeds=active_seeds(args.root), device="cuda:0")
    if any(m["status"] != "complete" for m in manifests):
        raise RuntimeError(f"incomplete {args.policy}/{args.suite} collection")


def orchestrate(args):
    root = Path(args.root).resolve()
    (root / "logs").mkdir(parents=True, exist_ok=True)
    proto = protocol(root)
    (root / "protocol.json").write_text(json.dumps(proto.to_dict(), indent=2))
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    jobs = [{"policy": p, "suite": s, "state": "pending"}
            for p in args.policies for s in proto.suites]
    status_path = root / "jobs.json"

    def save():
        temporary = status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"pid": os.getpid(), "jobs": jobs}, indent=2))
        temporary.replace(status_path)

    def execute(job):
        name = f"{job['policy']}__{job['suite']}"
        with (root / "logs" / f"{name}.log").open("a", buffering=1) as log:
            child = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), "worker", "--root", str(root),
                 "--policy", job["policy"], "--suite", job["suite"]],
                cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
            job.update(state="running", pid=child.pid, started_at=time.time())
            return child.wait()

    save()
    # Ordinary independent simulator processes, not assistant sub-agents.
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(execute, job): job for job in jobs}
        while futures:
            done, _ = concurrent.futures.wait(futures, timeout=10,
                                              return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                job = futures.pop(future)
                try:
                    code = future.result()
                    job.update(state="complete" if code == 0 else "error", exit_code=code)
                except Exception as exc:
                    job.update(state="error", error=str(exc))
                job["finished_at"] = time.time()
            save()
    if any(job["state"] != "complete" for job in jobs):
        raise RuntimeError("some collection jobs failed; see jobs.json and rerun to resume")
    print("Collection complete; raw data are ready for analysis.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "worker"])
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--policies", nargs="+", default=["smolvla"])
    parser.add_argument("--policy", choices=["smolvla", "knn", "dp"])
    parser.add_argument("--suite")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    (worker if args.command == "worker" else orchestrate)(args)


if __name__ == "__main__":
    main()
