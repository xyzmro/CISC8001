"""Behaviour-cloning training of the generative policies on LIBERO demonstrations.

Pipeline
--------
1. **feature cache** — one pass over the ``*_demo.hdf5`` files, encoding every frame with
   the frozen visual encoder and storing ``(feat, proprio, actions)`` per demonstration in
   ``runs/features/<suite>/t<task>/demo_<i>.npz``.  This is what makes training cheap:
   the cache is ~0.5 MB per demonstration and is reused by every epoch, every seed and
   every ablation.
2. **training** — a small MLP denoiser / velocity field over the flattened action chunk,
   conditioned on ``[visual feature, proprio, phase, task one-hot]``.  DP uses the DDPM
   epsilon objective with a cosine schedule, FM the rectified-flow velocity objective.
3. **checkpoint** — ``runs/ckpt/<kind>__<suite>.pt`` holding weights, the architecture
   config, the normalisation statistics and the task index.  ``fdlib.paper.learned``
   loads exactly this blob, so training and evaluation cannot drift apart.

Usage::

    python -m fdlib.paper.train --policies dp fm --suites libero_spatial --epochs 40
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import h5py
import numpy as np

from fdlib.data import DEMO_PROPRIO_KEYS
from fdlib.paths import find_demo_file

PROJECT_DIR = Path(__file__).resolve().parents[2]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


# --------------------------------------------------------------------- caching
def iter_demos(path, demo_cams=("agentview_rgb", "eye_in_hand_rgb")):
    """Yield ``(images (T,n_cam,H,W,3) uint8, proprio (T,15), actions (T,7))``.

    The demonstration files store robosuite's *raw* camera buffers, which are vertically
    flipped relative to what :func:`fdlib.envs.obs_images` feeds the policy at rollout
    time (verified: correlation with the live raw frame is +0.84, with the upright frame
    -0.40).  The images are therefore flipped here once, so training and evaluation see
    exactly the same orientation.
    """
    with h5py.File(path, "r") as f:
        keys = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[-1]))
        for key in keys:
            grp = f["data"][key]
            obs = grp["obs"]
            images = np.stack([np.stack([obs[cam][()] for cam in demo_cams], axis=1)], axis=0)[0]
            # raw -> upright (matching obs_images); .copy() because the reversed view has
            # negative strides, which torch.from_numpy does not accept
            images = np.ascontiguousarray(images[:, :, ::-1])
            proprio = np.concatenate(
                [np.asarray(obs[k], dtype=np.float32) for k in DEMO_PROPRIO_KEYS], axis=1
            )
            yield images, proprio, np.asarray(grp["actions"], dtype=np.float32)


def build_feature_cache(
    suite: str,
    task_ids: Sequence[int],
    out_root,
    encoder,
    max_demos: int = 50,
    overwrite: bool = False,
    verbose: bool = True,
    encode_vision: bool = True,
) -> Path:
    """Encode every demonstration of ``suite`` once; return the cache directory."""
    from libero.libero import benchmark

    cache_key = suite if encode_vision else f"{suite}__proprio"
    cache_dir = Path(out_root) / "features" / cache_key
    suite_obj = benchmark.get_benchmark_dict()[suite]()
    for task_id in task_ids:
        task = suite_obj.get_task(int(task_id))
        task_dir = cache_dir / f"t{int(task_id)}"
        task_dir.mkdir(parents=True, exist_ok=True)
        demo_path = find_demo_file(suite, task.name)
        if demo_path is None:
            print(f"  [skip] no demonstration file for {suite}/{task.name}")
            continue
        t0 = time.time()
        n_done = 0
        for i, (images, proprio, actions) in enumerate(iter_demos(demo_path)):
            if max_demos and i >= int(max_demos):
                break
            target = task_dir / f"demo_{i:03d}.npz"
            n_done += 1
            if target.exists() and not overwrite:
                continue
            if encode_vision:
                feats = []
                for lo in range(0, images.shape[0], 64):
                    feats.append(encoder.encode(images[lo : lo + 64]))
                feat = np.concatenate(feats, axis=0).astype(np.float16)
            else:  # proprio-only policy: no visual features needed at all
                feat = np.zeros((images.shape[0], 1), dtype=np.float16)
            np.savez_compressed(
                target, feat=feat, proprio=proprio.astype(np.float16), actions=actions
            )
        if verbose:
            print(
                f"  [cache] {cache_key} t{task_id}: {n_done} demos in {time.time() - t0:.1f}s"
            )
    return cache_dir


def load_cache(cache_dir, task_ids: Sequence[int]) -> Dict[int, List[Dict[str, np.ndarray]]]:
    """Load the per-demo cache into RAM (float32)."""
    out: Dict[int, List[Dict[str, np.ndarray]]] = {}
    for task_id in task_ids:
        demos = []
        for path in sorted((Path(cache_dir) / f"t{int(task_id)}").glob("demo_*.npz")):
            with np.load(path) as data:
                demos.append(
                    {
                        "feat": data["feat"].astype(np.float32),
                        "proprio": data["proprio"].astype(np.float32),
                        "actions": data["actions"].astype(np.float32),
                    }
                )
        if demos:
            out[int(task_id)] = demos
    return out



# -------------------------------------------------------------------- dataset
def compute_stats(cache: Dict[int, List[Dict[str, np.ndarray]]]) -> Dict[str, np.ndarray]:
    """Normalisation statistics over every cached transition."""
    feat = np.concatenate([d["feat"] for demos in cache.values() for d in demos], axis=0)
    prop = np.concatenate([d["proprio"] for demos in cache.values() for d in demos], axis=0)
    act = np.concatenate([d["actions"] for demos in cache.values() for d in demos], axis=0)
    return {
        "feat_mean": feat.mean(axis=0).astype(np.float32),
        "feat_std": (feat.std(axis=0) + 1e-3).astype(np.float32),
        "prop_mean": prop.mean(axis=0).astype(np.float32),
        "prop_std": (prop.std(axis=0) + 1e-3).astype(np.float32),
        "act_mean": act.mean(axis=0).astype(np.float32),
        "act_std": (act.std(axis=0) + 1e-3).astype(np.float32),
    }


class ChunkDataset:
    """One sample = (conditioning, normalised action chunk)."""

    def __init__(self, cache, task_ids, horizon, max_steps, stats, cond_mode: str = "vision"):
        self.cache = cache
        self.task_ids = list(task_ids)
        self.horizon = int(horizon)
        self.max_steps = int(max_steps)
        self.stats = stats
        self.cond_mode = cond_mode
        self.index = []
        for tid in self.task_ids:
            for di, demo in enumerate(cache.get(tid, [])):
                n = demo["actions"].shape[0]
                self.index.extend((tid, di, t) for t in range(n))
        self.action_dim = int(cache[self.task_ids[0]][0]["actions"].shape[1])
        self.n_tasks = len(self.task_ids)
        feat_dim = 0 if cond_mode == "proprio" else int(
            cache[self.task_ids[0]][0]["feat"].shape[1]
        )
        self.feat_dim = feat_dim
        self.cond_dim = feat_dim + 15 + 1 + self.n_tasks

    def __len__(self) -> int:
        return len(self.index)

    def sample(self, idx: int):
        tid, di, t = self.index[idx]
        demo = self.cache[tid][di]
        prop = (demo["proprio"][t] - self.stats["prop_mean"]) / self.stats["prop_std"]
        phase = np.array([min(t, self.max_steps) / max(self.max_steps, 1)], dtype=np.float32)
        onehot = np.zeros(self.n_tasks, dtype=np.float32)
        onehot[self.task_ids.index(tid)] = 1.0
        parts = [prop, phase, onehot]
        if self.cond_mode != "proprio":
            feat = (demo["feat"][t] - self.stats["feat_mean"]) / self.stats["feat_std"]
            parts.insert(0, feat)
        cond = np.concatenate(parts).astype(np.float32)
        chunk = demo["actions"][t : t + self.horizon]
        if chunk.shape[0] < self.horizon:  # edge padding, same rule as DemoBank
            pad = np.repeat(chunk[-1:], self.horizon - chunk.shape[0], axis=0)
            chunk = np.concatenate([chunk, pad], axis=0)
        target = ((chunk - self.stats["act_mean"]) / self.stats["act_std"]).reshape(-1)
        return cond, target.astype(np.float32)


class _TorchDataset:
    """``torch.utils.data.Dataset`` view over :class:`ChunkDataset`."""

    def __init__(self, base: ChunkDataset):
        self.base = base

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        cond, target = self.base.sample(idx)
        return cond, target



# ------------------------------------------------------------------- training
def train_policy(
    kind: str,
    suite: str,
    task_ids: Sequence[int],
    out_root,
    *,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1e-3,
    horizon: int = 8,
    max_steps: int = 300,
    hidden: int = 512,
    n_blocks: int = 3,
    demos_per_task: int = 50,
    encoder_name: str = "mobilenet_v3_large",
    device: str = "cuda:0",
    seed: int = 0,
    cond_mode: str = "vision",
    verbose: bool = True,
) -> Path:
    """Train one generative policy on one suite; returns the checkpoint path."""
    import torch
    from torch.utils.data import DataLoader

    from fdlib.config import VisualConfig
    from fdlib.features import VisualEncoder
    from fdlib.paper.learned import ChunkNet, cosine_betas

    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    use_vision = cond_mode != "proprio"
    encoder = VisualEncoder(VisualConfig(extractor=encoder_name, device=device)) if use_vision else None
    cache_dir = build_feature_cache(
        suite, task_ids, out_root, encoder, max_demos=demos_per_task,
        verbose=verbose, encode_vision=use_vision,
    )
    cache = load_cache(cache_dir, task_ids)
    if not cache:
        raise RuntimeError(f"no cached demonstrations for {suite}")
    stats = compute_stats(cache)
    base = ChunkDataset(cache, list(cache.keys()), horizon, max_steps, stats, cond_mode)
    loader = DataLoader(
        _TorchDataset(base),
        batch_size=batch_size,
        shuffle=True,
        # the whole cache lives in RAM: worker processes would only copy it
        num_workers=0,
        # a tiny cache (smoke runs) must still produce at least one batch
        drop_last=len(base) > batch_size,
    )
    net = ChunkNet(base.cond_dim, base.action_dim * horizon, hidden, n_blocks).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    diff_steps = 100
    betas = torch.from_numpy(cosine_betas(diff_steps)).to(dev)
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)

    if verbose:
        print(
            f"[train] {kind} on {suite}: {len(base)} transitions, "
            f"{len(cache)} tasks, cond_dim={base.cond_dim}, dev={dev}"
        )
    for epoch in range(epochs):
        t0 = time.time()
        running, n_batches = 0.0, 0
        for cond, target in loader:
            cond, target = cond.to(dev), target.to(dev)
            b = target.shape[0]
            if kind == "dp":
                noise = torch.randn_like(target)
                step = torch.randint(0, diff_steps, (b,), device=dev)
                a_bar = alpha_bar[step][:, None]
                xt = torch.sqrt(a_bar) * target + torch.sqrt(1.0 - a_bar) * noise
                pred = net(xt, step.float() / diff_steps, cond)
                loss = torch.nn.functional.mse_loss(pred, noise)
            elif kind == "fm":
                noise = torch.randn_like(target)
                t = torch.rand(b, device=dev)
                xt = (1.0 - t[:, None]) * target + t[:, None] * noise
                pred = net(xt, t, cond)
                loss = torch.nn.functional.mse_loss(pred, noise - target)
            else:
                raise ValueError(f"unknown generative policy {kind!r}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            running += float(loss.item())
            n_batches += 1
        sched.step()
        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            print(
                f"  [epoch {epoch:3d}] loss={running / max(n_batches, 1):.4f} "
                f"({time.time() - t0:.2f}s)"
            )

    ckpt = Path(out_root) / "ckpt" / (
        f"{kind}__{suite}" + ("__proprio" if cond_mode == "proprio" else "") + ".pt"
    )
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "kind": kind,
        "suite": suite,
        "horizon": int(horizon),
        "action_dim": int(base.action_dim),
        "cond_dim": int(base.cond_dim),
        "hidden": int(hidden),
        "n_blocks": int(n_blocks),
        "n_tasks": int(base.n_tasks),
        "task_index": {str(t): i for i, t in enumerate(base.task_ids)},
        "max_steps": int(max_steps),
        "encoder": encoder_name,
        "cond_mode": cond_mode,
        "diffusion_steps": diff_steps,
        "infer_steps": 20,
        "ode_steps": 10,
        "epochs": int(epochs),
        "n_transitions": int(len(base)),
    }
    # Plain numeric lists preserve float32 statistics while allowing PyTorch
    # 2.6+'s default weights_only loader; numpy pickles require extra globals.
    torch.save({"state_dict": net.state_dict(), "config": config,
                "stats": {key: value.tolist() for key, value in stats.items()}}, str(ckpt))
    (ckpt.parent / f"{kind}__{suite}.json").write_text(json.dumps(config, indent=2))
    if verbose:
        print(f"[train] checkpoint -> {ckpt}")
    return ckpt


# ------------------------------------------------------------------------ cli
def main(argv=None):
    """``python -m fdlib.paper.train --policies dp fm --suites libero_spatial``."""
    from fdlib.paper.protocol import get_preset

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", default="local", choices=["smoke", "local", "paper"])
    p.add_argument("--policies", nargs="+", default=["dp", "fm"])
    p.add_argument("--suites", nargs="+", default=None)
    p.add_argument("--tasks", nargs="+", type=int, default=None,
                   help="task indices (default: the preset's per-suite selection)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--horizon", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--n-blocks", type=int, default=3)
    p.add_argument("--demos-per-task", type=int, default=50)
    p.add_argument("--encoder", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-root", default=None)
    args = p.parse_args(argv)

    proto = get_preset(args.preset)
    out_root = Path(args.out_root) if args.out_root else proto.root
    suites = args.suites or proto.suites
    horizon = args.horizon or proto.horizon
    max_steps = args.max_steps or proto.max_steps
    encoder = args.encoder or proto.encoder

    for kind in args.policies:
        if kind not in ("dp", "fm"):
            print(f"[skip] {kind}: only dp/fm are trained here (SmolVLA is an adapter)")
            continue
        for suite in suites:
            tasks = args.tasks if args.tasks is not None else proto.task_ids(suite)
            print(f"\n=== train {kind} / {suite} / tasks={tasks} ===")
            train_policy(
                kind,
                suite,
                tasks,
                out_root,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                horizon=horizon,
                max_steps=max_steps,
                hidden=args.hidden,
                n_blocks=args.n_blocks,
                demos_per_task=args.demos_per_task,
                encoder_name=encoder,
                device=args.device,
                seed=args.seed,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

