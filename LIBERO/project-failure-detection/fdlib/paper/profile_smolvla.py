"""Isolated, measured per-signal overhead for the report's SmolVLA column."""
import json
import time
from pathlib import Path

import numpy as np
import torch

from fdlib.envs import obs_images, obs_proprio, set_init_state
from fdlib.features import VisualEncoder
from fdlib.paper.analysis import load_run, fit_indices
from fdlib.paper.collect import build_cfg, setup_task
from fdlib.scoring import SignalScorer, stack_raw


def profile(proto, repeats=20):
    target = proto.root / "smolvla_runtime_profile.json"
    if target.exists():
        return json.loads(target.read_text())
    cfg = build_cfg(proto)
    cfg.signals.visual.device = "cuda:0"
    encoder = VisualEncoder(cfg.signals.visual)
    rows = []

    def measure(fn):
        for _ in range(3):
            fn()
        samples = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            samples.append(1000 * (time.perf_counter() - start))
        return float(np.median(samples))

    for suite in proto.suites:
        run = load_run(proto, "smolvla", suite, 0)
        scorer = SignalScorer(cfg.signals, device="cuda:0")
        scorer.fit(stack_raw([run.episodes[i].raw for i in fit_indices(run)]))
        env, task, policy, extractor, states = setup_task(
            "smolvla", suite, 0, proto, cfg, encoder, "cuda:0")
        try:
            env.reset()
            obs = set_init_state(env, states[0])
            for _ in range(cfg.env.settle_steps):
                obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], np.float32))
            policy.set_instruction(task.language)
            policy.n_samples = policy.monitor_samples = 1
            t1 = measure(lambda: policy.act(obs, 0))
            policy.n_samples = policy.monitor_samples = 8
            t8 = measure(lambda: policy.act(obs, 0))
            out = policy.act(obs, 0)
            raw = extractor.compute(obs, 0, out, proto.max_steps)
            chunks, action_range = out.sampled_chunks, extractor.action_range
            sd = measure(lambda: (chunks.std(0) / action_range).mean())
            temporal = measure(lambda: np.abs(out.action_chunk[1:] - out.action_chunk[:-1]).mean()
                               / action_range.mean())
            images = obs_images(obs)[None]
            visual = measure(lambda: scorer.vis_scorer.score(encoder.encode(images)[0]))
            state = np.concatenate([obs_proprio(obs), [0]]).astype(np.float32)
            state_ms = measure(lambda: scorer.state_scorer.score(state, 0.5 / proto.time_bins))
            raw_batch = {key: np.asarray(value)[None] for key, value in raw.items()}
            density = (np.array([scorer.vis_scorer.score(raw["vis_feat"])]),
                       np.array([scorer.state_scorer.score(state, 0.5 / proto.time_bins)]))
            mm = measure(lambda: (((scorer._mm_features(raw_batch, density) - scorer.mm_mean)
                                    / scorer.mm_std) ** 2).mean())
            sampling = t8 - t1 + sd
            rows.append({"suite": suite, "policy_forward": t1,
                         "action_disagreement": sampling, "temporal_inconsistency": temporal,
                         "obs_density": visual, "time_state_density": state_ms,
                         "multimodal_anomaly": sampling + temporal + visual + state_ms + mm,
                         "full_K8_forward": t8, "fit_episodes": len(fit_indices(run)),
                         "parameter_count": sum(p.numel() for p in policy.inner.parameters())})
        finally:
            env.close()
        del policy, scorer, run
        torch.cuda.empty_cache()
    keys = ["policy_forward", "action_disagreement", "temporal_inconsistency", "obs_density",
            "time_state_density", "multimodal_anomaly"]
    result = {"unit": "ms", "repeats": repeats, "warmups": 3,
              "aggregation": "mean of per-suite medians; one observation, two cameras",
              "scope": "incremental independent-monitor cost relative to K=1; dependencies included",
              "device": torch.cuda.get_device_name(), "suites": rows,
              "mean_ms": {key: float(np.mean([row[key] for row in rows])) for key in keys}}
    target.write_text(json.dumps(result, indent=2))
    return result
