"""Check exact action equality and measure inference speed before enabling replay."""
import json
import os
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from fdlib.envs import set_init_state
from fdlib.features import VisualEncoder
from fdlib.paper.collect import build_cfg, setup_task
from fdlib.paper.protocol import get_preset
from fdlib.paper.smolvla import prepare_observation
from fdlib.paper.smolvla_fast import CudaChunkReplay

ROOT = PROJECT.parent.parent / "result/paper_baselines_20261116"


def main():
    proto = get_preset("paper_baselines", out_root=str(ROOT))
    cfg = build_cfg(proto)
    cfg.signals.visual.device = "cuda:0"
    encoder = VisualEncoder(cfg.signals.visual)
    env, task, policy, _, states = setup_task(
        "smolvla", "libero_object", 9, proto, cfg, encoder, "cuda:0")
    examples = []
    for init_id in (3, 0):
        env.reset()
        obs = set_init_state(env, states[init_id])
        for _ in range(10):
            obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], np.float32))
        for variant in ("nominal", "occlusion", "appearance", "paraphrase", "robot_state"):
            changed = dict(obs)
            instruction = task.language
            if variant == "occlusion":
                changed['agentview_image'] = obs['agentview_image'].copy()
                changed['agentview_image'][60:140, 60:140] = 0
            elif variant == "appearance":
                changed['robot0_eye_in_hand_image'] = 255 - obs['robot0_eye_in_hand_image']
            elif variant == "paraphrase":
                instruction = "Please " + task.language
            elif variant == "robot_state":
                changed['robot0_eef_pos'] = obs['robot0_eef_pos'] + np.array([0.01, -0.01, 0.02])
                changed['robot0_gripper_qpos'] = obs['robot0_gripper_qpos'] + 0.003
            raw = prepare_observation(changed, instruction, policy.input_config)
            batch = policy.preprocess({k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
                                       for k, v in raw.items()})
            repeated = {k: (v.repeat((16,) + (1,) * (v.ndim - 1))
                           if torch.is_tensor(v) and v.ndim and v.shape[0] == 1 else v)
                        for k, v in batch.items()}
            generator = torch.Generator(device="cuda:0").manual_seed(100 + 10 * init_id + len(examples))
            noise = torch.randn((16, policy.native_horizon, policy.inner.config.max_action_dim),
                                generator=generator, device="cuda:0")
            examples.append((init_id, variant, repeated, noise))
    env.close()
    worker = next(j for j in json.loads((ROOT / 'jobs.json').read_text())['jobs']
                  if j['policy'] == 'smolvla' and j['suite'] == 'libero_object')
    pid = worker['pid']
    command = Path(f'/proc/{pid}/cmdline').read_bytes()
    if b'run_report_study.py' not in command:
        raise RuntimeError('worker PID no longer identifies the expected collector')
    # Short isolated benchmark; SIGCONT is guaranteed even when capture fails.
    os.kill(pid, signal.SIGSTOP)
    try:
        references = []
        with torch.no_grad():
            for _, _, batch, noise in examples:
                references.append(policy.inner.predict_action_chunk(dict(batch), noise=noise).clone())
        torch.cuda.synchronize()
        batch, noise = examples[0][2:]

        def measure(fn, n=12):
            for _ in range(2):
                fn()
            samples = []
            for _ in range(n):
                torch.cuda.synchronize()
                tic = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                samples.append(1000 * (time.perf_counter() - tic))
            return float(np.median(samples))

        eager_ms = measure(lambda: policy.inner.predict_action_chunk(dict(batch), noise=noise))
        fast = CudaChunkReplay(policy.inner)
        comparisons = []
        for (init_id, variant, changed, sample_noise), reference in zip(examples, references):
            actual = fast(changed, sample_noise).clone()
            torch.cuda.synchronize()
            error = float((actual - reference).abs().max())
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            comparisons.append({'init_id': init_id, 'variant': variant, 'max_abs_error': error})
        replay_ms = measure(lambda: fast(batch, noise))
        result = {'status': 'passed', 'comparisons': comparisons, 'eager_ms': eager_ms,
                  'replay_ms': replay_ms, 'speedup': eager_ms / replay_ms,
                  'checkpoint': policy.metadata, 'time': time.time()}
        (ROOT / 'cuda_replay_validation.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    finally:
        os.kill(pid, signal.SIGCONT)


if __name__ == '__main__':
    main()
