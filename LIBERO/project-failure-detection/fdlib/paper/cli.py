"""Command line entry point of the paper apparatus.

    python -m fdlib.paper.cli train    --preset local        # DP + FM checkpoints
    python -m fdlib.paper.cli collect  --preset local        # rollouts -> runs/episodes
    python -m fdlib.paper.cli analyze  --preset local        # signals -> runs/analysis
    python -m fdlib.paper.cli ablate   --preset local        # Table 5 ablations
    python -m fdlib.paper.cli sweep-k  --preset local        # Table 5 row (a): samples K
    python -m fdlib.paper.cli finalize --preset local        # tables + figures -> paper/

``finalize`` is the only step that writes into ``paper/``: it renders the five LaTeX
tables and the figures from ``runs/aggregate/<tag>/`` so that a table and its figure can
never disagree.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from fdlib.paper.protocol import get_preset  # noqa: E402


def _proto(args):
    overrides = {}
    for key in ("alpha", "n_fit", "n_cal", "n_eval", "n_shift_inits", "n_probe", "max_steps",
                "n_samples", "monitor_samples", "tag", "n_tasks", "execution_horizon", "camera_size", "settle_steps",
                "include_supervised_baselines"):
        value = getattr(args, key, None)
        if value is not None:
            overrides[key] = value
    proto = get_preset(args.preset, **overrides)
    if getattr(args, "out_root", None):
        proto.out_root = args.out_root
    for key in ("policies", "suites", "seeds"):
        if getattr(args, key, None) is not None:
            setattr(proto, key, list(getattr(args, key)))
    return proto


def cmd_plan(args) -> int:
    from fdlib.paper.experiment import build_plan, check_prerequisites

    result = build_plan(_proto(args), args.tasks, args.ckpt, args.ckpt_revision, args.smolvla_config)
    if args.command == "preflight":
        result = check_prerequisites(result, args.device)
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.report:
        path = Path(args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    return 2 if result["status"] == "blocked" else 0


def cmd_train(args) -> int:
    from fdlib.paper.collect import build_cfg
    from fdlib.paper.train import train_policy

    proto = _proto(args)
    from fdlib.paper.experiment import prepare_libero_paths
    prepare_libero_paths(proto.root)
    for policy in proto.policies:
        if policy not in ("dp", "fm"):
            print(f"[skip] {policy}: not trainable here (SmolVLA is an adapter)")
            continue
        for suite in args.suites or proto.suites:
            tasks = args.tasks if args.tasks is not None else proto.task_ids(suite)
            print(f"\n=== train {policy} / {suite} / tasks={tasks} ===")
            train_policy(
                policy, suite, tasks, proto.root,
                epochs=args.epochs, horizon=proto.horizon, max_steps=proto.max_steps,
                demos_per_task=args.demos_per_task, encoder_name=proto.encoder,
                device=args.device, seed=args.seed, cond_mode=args.cond_mode,
            )
    return 0


def cmd_collect(args) -> int:
    from fdlib.paper.collect import collect_all

    proto = _proto(args)
    from fdlib.paper.experiment import prepare_libero_paths
    prepare_libero_paths(proto.root)
    manifests = collect_all(
        proto,
        policies=args.policies,
        suites=args.suites,
        tasks=args.tasks,
        seeds=args.seeds,
        device=args.device,
        tune=args.tune,
        tune_inits=args.tune_inits,
        n_samples=args.n_samples,
        skip_existing=not args.no_skip,
        ckpt=args.ckpt, smolvla_config=args.smolvla_config, ckpt_revision=args.ckpt_revision,
    )
    return 2 if any(m.get("status") == "error" for m in manifests) else 0


def cmd_analyze(args) -> int:
    from fdlib.paper.analysis import analyze_all

    proto = _proto(args)
    reports = analyze_all(
        proto, policies=args.policies, suites=args.suites, seeds=args.seeds,
        tag=args.tag, alpha=args.alpha, device=args.device,
        skip_existing=args.skip_existing,
    )
    print(f"[analyze] {len(reports)} runs")
    expected = len(proto.policies) * len(proto.suites) * len(proto.seeds)
    return 0 if len(reports) == expected else 2


def cmd_ablate(args) -> int:
    from fdlib.paper.analysis import ablate_all

    proto = _proto(args)
    ablate_all(
        proto, policies=args.policies, suites=args.suites, seeds=args.seeds,
        tag=args.tag, device=args.device,
    )
    return 0


def cmd_sweep_k(args) -> int:
    from fdlib.paper.aggregate import sweep_samples

    proto = _proto(args)
    sweep_samples(proto, ks=args.ks or [2, 4, 8, 16], policies=args.policies,
                  base_tag=args.tag)
    return 0


def cmd_finalize(args) -> int:
    from fdlib.paper.aggregate import aggregate_all
    from fdlib.paper.figures import TABLE_DIRS, render_all_figures
    from fdlib.paper.tables import render_all

    proto = _proto(args)
    paper_dir = Path(args.paper_dir) if getattr(args, "paper_dir", None) else None
    base = paper_dir if paper_dir else TABLE_DIRS["table1"].parent
    dirs = {name: base / path.name for name, path in TABLE_DIRS.items()}
    tables = aggregate_all(proto, args.tag)
    print("[tables]")
    rendered = render_all(tables)  # in-memory only; each table goes to its own folder
    for name, payload in tables.items():
        target = dirs[name]
        target.mkdir(parents=True, exist_ok=True)
        (target / "table.tex").write_text(rendered[name] + "\n")
        (target / "numbers.json").write_text(json.dumps(payload, indent=1, default=float))
        print(f"  {name} -> {target / 'table.tex'}")
    print("[figures]")
    render_all_figures(tables, paper_dir=base)
    return 0


def cmd_all(args) -> int:
    for command in (cmd_train, cmd_collect, cmd_analyze, cmd_ablate):
        code = command(args)
        if code:
            return code
    return cmd_finalize(args)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("command", choices=sorted(COMMANDS))
    p.add_argument("--preset", default="local", choices=["smoke", "local", "paper", "smolvla_smoke", "cross_arch", "paper_baselines"])
    p.add_argument("--policies", nargs="+", default=None)
    p.add_argument("--suites", nargs="+", default=None)
    p.add_argument("--tasks", nargs="+", type=int, default=None)
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--alpha", type=float, default=None)
    p.add_argument("--n-samples", type=int, default=None)
    p.add_argument("--monitor-samples", type=int, default=None,
                   help="total independent draws for fixed-trajectory K ablation")
    p.add_argument(
        "--ks",
        nargs="+",
        type=int,
        default=None,
        help="(sweep-k only) sample counts K collected under <tag>-K<k>",
    )
    p.add_argument("--n-cal", type=int, default=None)
    p.add_argument("--n-fit", type=int, default=None)
    p.add_argument("--n-eval", type=int, default=None)
    p.add_argument("--n-shift-inits", type=int, default=None)
    p.add_argument("--n-probe", type=int, default=None)
    p.add_argument("--n-tasks", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument(
        "--cond-mode",
        default="vision",
        choices=["vision", "proprio"],
        help="policy conditioning: frozen visual features + proprio, or proprio only",
    )
    p.add_argument("--demos-per-task", type=int, default=50)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--ckpt", default=None, help="local path or HF model ID; SmolVLA defaults to lerobot/smolvla_libero")
    p.add_argument("--ckpt-revision", default=None, help="HF commit/tag; official SmolVLA defaults to a pinned commit")
    p.add_argument("--smolvla-config", default=None, help="JSON with camera_map, state_mode and image_transform")
    p.add_argument("--execution-horizon", type=int, default=None)
    p.add_argument("--camera-size", type=int, default=None)
    p.add_argument("--settle-steps", type=int, default=None)
    p.add_argument("--include-supervised-baselines", action="store_true", default=None,
                   help="enable the explicitly supervised leave-one-shift-out ensemble")
    p.add_argument("--report", default=None, help="write plan/preflight JSON here")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-root", default=None)
    p.add_argument(
        "--paper-dir",
        default=None,
        help="where finalize writes table.tex/figures (default: the repo's paper/)",
    )
    p.add_argument(
        "--tune", action="store_true", help="tune severities to the 30-70%% band"
    )
    p.add_argument("--tune-inits", type=int, default=2)
    p.add_argument("--no-skip", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    return p


COMMANDS = {
    "plan": cmd_plan,
    "preflight": cmd_plan,
    "train": cmd_train,
    "collect": cmd_collect,
    "analyze": cmd_analyze,
    "ablate": cmd_ablate,
    "sweep-k": cmd_sweep_k,
    "finalize": cmd_finalize,
    "all": cmd_all,
}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return COMMANDS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())

