"""Protocol/adapter regression tests. Synthetic episodes are not research results."""

import json
import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

import numpy as np
import torch

from fdlib.config import DemoConfig, EnvConfig, PolicyConfig
from fdlib.conformal import SplitConformal
from fdlib.features import VisualEncoder
from fdlib.paper.analysis import RunData, analyze_run, score_run, validate_splits, ablate_run
from fdlib.paper.aggregate import aggregate_all, build_tab4
from fdlib.paper.cli import _proto, build_parser
from fdlib.paper.collect import build_cfg, collect_task
from fdlib.paper.experiment import build_plan
from fdlib.paper.protocol import Protocol, allocate_initial_states, get_preset
from fdlib.paper.smolvla import SmolVLAPolicy, SmolVLAInputConfig, prepare_observation
from fdlib.paper.tables import render_all
from fdlib.perturbations import ParaphraseShift
from fdlib.policies import BasePolicy, PolicyOutput
from fdlib.rollouts import Episode, run_episode, save_episode


def observation():
    return {
        "agentview_image": np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3),
        "robot0_eye_in_hand_image": np.ones((3, 4, 3), dtype=np.uint8) * 17,
        "robot0_eef_pos": np.array([0.1, 0.2, 0.3]),
        "robot0_eef_quat": np.array([0, 0, 0, 1.0]),
        "robot0_gripper_qpos": np.array([0.01, -0.01]),
        "robot0_joint_pos": np.zeros(7),
    }


class FakeInner:
    def __init__(self):
        self.config = SimpleNamespace(
            chunk_size=6, max_action_dim=32, action_feature=SimpleNamespace(shape=(7,)),
            input_features={"observation.state": SimpleNamespace(shape=(8,))},
            image_features={"observation.images.camera1": None, "observation.images.camera2": None},
            rtc_config=None,
        )
        self.calls = []

    def reset(self):
        pass

    def select_action(self, batch):
        raise AssertionError("action queue must not be used for stochastic chunk sampling")

    def predict_action_chunk(self, batch, noise):
        self.calls.append((batch, noise.clone()))
        return noise[:, :, :7] * 0.01 + torch.arange(6)[None, :, None] * 0.03


def fake_policy(k=3, execution=1):
    policy = SmolVLAPolicy.__new__(SmolVLAPolicy)
    policy.inner = FakeInner()
    policy.device = torch.device("cpu")
    policy.seen_instructions = []

    def preprocess(raw):
        policy.seen_instructions.append(raw["task"])
        result = {key: value[None] for key, value in raw.items() if torch.is_tensor(value)}
        result["observation.language.tokens"] = torch.tensor([[len(raw["task"])]])
        return result

    policy.preprocess = preprocess
    policy.postprocess = lambda actions: actions * 2.0 + 0.1
    policy._configure(PolicyConfig(horizon=4, n_samples=k, seed=42, execution_horizon=execution),
                      None, None, SmolVLAInputConfig())
    policy.set_instruction("pick up the black bowl")
    return policy


class AdapterTests(unittest.TestCase):
    def test_loader_honors_requested_device_before_loading_weights(self):
        inner = FakeInner()
        inner.config.device = "cuda"
        inner.to = lambda device: inner
        inner.eval = lambda: inner
        calls = []

        def load(path, config, strict):
            calls.append((path, config.device, strict))
            return inner

        names = ("lerobot", "lerobot.configs", "lerobot.configs.policies", "lerobot.policies",
                 "lerobot.policies.smolvla", "lerobot.policies.smolvla.modeling_smolvla",
                 "lerobot.policies.factory")
        modules = {name: ModuleType(name) for name in names}
        modules["lerobot.configs.policies"].PreTrainedConfig = SimpleNamespace(
            from_pretrained=lambda path: inner.config)
        modules["lerobot.policies.smolvla.modeling_smolvla"].SmolVLAPolicy = SimpleNamespace(
            from_pretrained=load)
        modules["lerobot.policies.factory"].make_pre_post_processors = lambda *a, **k: (
            lambda x: x, lambda x: x)
        with patch.dict(sys.modules, modules), \
             patch("fdlib.paper.smolvla.resolve_checkpoint", return_value=("/fake", {"revision": "test"})):
            SmolVLAPolicy(cfg=PolicyConfig(horizon=4), device="cpu")
        self.assertEqual(calls, [("/fake", "cpu", True)])

    def test_missing_encoder_weights_do_not_silently_use_random_features(self):
        encoder = VisualEncoder.__new__(VisualEncoder)
        with patch("fdlib.features.models.mobilenet_v3_large", side_effect=OSError("offline")):
            with self.assertRaisesRegex(RuntimeError, "pretrained"):
                encoder._build("mobilenet_v3_large")

    def test_official_image_orientation_and_eight_dimensional_state(self):
        obs = observation()
        batch = prepare_observation(obs, "pick up the bowl", SmolVLAInputConfig())
        self.assertEqual(batch["observation.state"].shape, (8,))
        np.testing.assert_allclose(batch["observation.state"][:3], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(batch["observation.images.camera1"][:, 0, 0],
                                   obs["agentview_image"][-1, -1] / 255.)

    def test_independent_full_chunks_and_postprocessing(self):
        policy = fake_policy()
        out = policy.act(observation(), 0)
        self.assertEqual(out.sampled_chunks.shape, (3, 4, 7))
        batch, noise = policy.inner.calls[0]
        self.assertEqual(noise.shape, (3, 6, 32))
        self.assertFalse(torch.equal(noise[0], noise[1]))
        self.assertTrue(torch.equal(batch["observation.state"][0], batch["observation.state"][2]))
        expected = (noise[:, :4, :7] * 0.01 + torch.arange(4)[None, :, None] * 0.03) * 2 + 0.1
        np.testing.assert_allclose(out.sampled_chunks, expected.numpy())
        self.assertFalse(np.allclose(out.sampled_chunks[:, 0], out.sampled_chunks[:, 1]))
        self.assertTrue(any(np.array_equal(out.action_chunk, chunk) for chunk in out.sampled_chunks))

    def test_reproducible_seed_and_real_instruction(self):
        policy = fake_policy()
        first = policy.act(observation(), 0).sampled_chunks.copy()
        policy.set_seed(42)
        policy.reset()
        policy.set_instruction("grasp the bowl")
        second = policy.act(observation(), 0).sampled_chunks
        np.testing.assert_array_equal(first, second)
        self.assertEqual(policy.seen_instructions[-1], "grasp the bowl")

    def test_execution_stride_keeps_sample_chunks_aligned(self):
        policy = fake_policy(execution=2)
        first = policy.act(observation(), 0)
        second = policy.act(observation(), 1)
        self.assertEqual(len(policy.inner.calls), 1)
        np.testing.assert_array_equal(second.sampled_chunks[:, :3], first.sampled_chunks[:, 1:])
        policy.act(observation(), 2)
        self.assertEqual(len(policy.inner.calls), 2)

    def test_wrong_checkpoint_action_space_is_rejected(self):
        policy = fake_policy()
        policy.inner.config.action_feature.shape = (6,)
        with self.assertRaisesRegex(ValueError, "7 actions"):
            policy._configure(policy.cfg, None, None, SmolVLAInputConfig())

    def test_monitor_budget_does_not_expand_action_selection_candidates(self):
        policy = fake_policy(k=3)
        policy.monitor_samples = 16
        out = policy.act(observation(), 0)
        self.assertEqual(len(out.sampled_chunks), 16)
        self.assertTrue(any(np.array_equal(out.action_chunk, x) for x in out.sampled_chunks[:3]))
        self.assertEqual(out.extras["n_samples"], 3)

    def test_nested_sample_descriptors_require_real_independent_draws(self):
        from fdlib.config import SignalConfig
        from fdlib.scoring import DescriptorExtractor
        encoder = SimpleNamespace(encode=lambda images: np.ones((1, 4), dtype=np.float32))
        extractor = DescriptorExtractor(SignalConfig(), -np.ones(7), np.ones(7), encoder)
        policy = fake_policy(k=3)
        policy.monitor_samples = 16
        out = policy.act(observation(), 0)
        raw = extractor.compute(observation(), 0, out, 100)
        self.assertAlmostEqual(float(raw["act_std"]), float(out.sampled_chunks[:3].std(0).mean()/2))
        self.assertAlmostEqual(float(raw["act_std_k16"]), float(out.sampled_chunks.std(0).mean()/2))

    def test_paraphrase_reaches_policy_inside_rollout(self):
        policy = fake_policy()
        env = SimpleNamespace(reset=lambda: None, set_init_state=lambda _: observation(),
                              step=lambda _: (observation(), 0, False, {}), check_success=lambda: True)
        extractor = SimpleNamespace(reset=lambda: None,
                                    compute=lambda *args: {"t_frac": np.float32(0)})
        pert = ParaphraseShift(magnitude=1.0, seed=4)
        with patch("fdlib.rollouts.get_sim_state", return_value=np.zeros(1)), \
             patch("fdlib.rollouts.object_velocity_norm", return_value=0.0):
            ep = run_episode(env, policy, extractor, pert, np.zeros(1),
                             DemoConfig(env=EnvConfig(max_steps=1)),
                             instruction="pick up the black bowl and place it on the plate")
        self.assertNotEqual(ep.meta["instruction"], "pick up the black bowl and place it on the plate")
        self.assertEqual(policy.seen_instructions[-1], ep.meta["instruction"])
        self.assertIn("policy_mean", ep.meta["timing_ms"])


class CalibrationTests(unittest.TestCase):
    def test_small_sample_requires_infinite_threshold(self):
        conf = SplitConformal(0.05, "episode").fit({"s": [np.array([i]) for i in range(6)]})
        self.assertTrue(np.isinf(conf.threshold("s")))
        self.assertIsNone(conf.alarm_step("s", np.array([10000.])))
        self.assertIsNone(conf.to_dict()["s"]["episode"])
        json.dumps(conf.to_dict(), allow_nan=False)

    def test_exact_order_statistic(self):
        conf = SplitConformal(0.4, "episode").fit({"s": [np.array([i]) for i in [10, 20, 30, 40]]})
        self.assertEqual(conf.threshold("s"), 30)

    def test_causal_window_does_not_alarm_before_it_is_full(self):
        conf = SplitConformal(0.5, "episode").fit({"s": [np.array([1.]), np.array([2.])]})
        self.assertIsNone(conf.alarm_step("s", np.array([10., 10.]), window=3))
        self.assertEqual(conf.alarm_step("s", np.array([10., 10., 10.]), window=3), 2)

    def test_empty_calibration_is_an_error(self):
        with self.assertRaises(ValueError):
            SplitConformal().fit({"s": []})


def synthetic_episode(split, init_id, shift="nominal", success=True, offset=0.0):
    phase = np.linspace(0, 1, 6).astype(np.float32)
    values = phase + 0.1 + offset
    raw = {"act_std": values, "temporal_diff": values * 2, "act_norm": values,
           "nn_dist_mean": values * 0.5, "t_frac": phase,
           "vis_feat": np.stack([values, values ** 2, np.sin(values)], axis=1),
           "state_feat": np.stack([values, phase], axis=1)}
    return Episode(meta={"suite": "libero_spatial", "task_id": 0, "init_id": init_id,
                         "split": split, "shift": shift, "magnitude": 0.5,
                         "policy": "smolvla", "seed": 0},
                   success=success, length=6, raw=raw, actions=np.zeros((6, 7)),
                   progress=phase, onset=4, onset_alt=3, onset_contact=4,
                   onset_stall=3, onset_fixed=1)


class ProtocolTests(unittest.TestCase):
    def test_group_assignment_is_disjoint_and_policy_independent(self):
        proto = get_preset("cross_arch")
        a = allocate_initial_states(50, proto, 3)
        proto.policies = ["smolvla"]
        b = allocate_initial_states(50, proto, 3)
        self.assertEqual(a, b)
        self.assertEqual([len(a[k]) for k in ("fit", "cal", "eval")], [8, 24, 12])
        self.assertEqual(len(set(sum(a.values(), []))), 44)

    def test_small_pool_never_duplicates_initial_states(self):
        groups = allocate_initial_states(5, get_preset("cross_arch"), 0, n_tune=2)
        self.assertTrue(all(groups.values()))
        self.assertEqual(len(set(sum(groups.values(), []))), 5)

    def test_old_leaking_splits_are_rejected(self):
        eps = [synthetic_episode("fit", 0), synthetic_episode("cal", 0)]
        run = RunData("smolvla", "libero_spatial", 0, {}, eps, [e.meta for e in eps])
        with self.assertRaisesRegex(ValueError, "both fit and cal"):
            validate_splits(run)

    def test_no_calibration_or_test_fallback_when_fit_is_missing(self):
        eps = [synthetic_episode("cal", 0), synthetic_episode("eval", 1)]
        run = RunData("smolvla", "libero_spatial", 0, {}, eps, [e.meta for e in eps])
        with self.assertRaisesRegex(RuntimeError, "separate fit and cal"):
            score_run(run, get_preset("smolvla_smoke"), device="cpu")

    def test_detector_fitting_excludes_calibration_and_evaluation(self):
        eps = [synthetic_episode("fit", 0, offset=0.0),
               synthetic_episode("cal", 1, offset=10.0),
               synthetic_episode("eval", 2, offset=20.0)]
        run = RunData("smolvla", "libero_spatial", 0, {}, eps, [e.meta for e in eps])
        with patch("fdlib.paper.analysis.SignalScorer") as scorer:
            scorer.return_value.score_episode.return_value = {s: np.ones(6) for s in (
                "action_disagreement", "temporal_inconsistency", "obs_density",
                "time_state_density", "multimodal_anomaly")}
            scores = score_run(run, get_preset("smolvla_smoke"), device="cpu")
            fitted = scorer.return_value.fit.call_args[0][0]
        np.testing.assert_array_equal(fitted["vis_feat"], eps[0].raw["vis_feat"])
        self.assertEqual((scores["fit"], scores["cal"], scores["holdout"]), ([0], [1], [2]))

    def test_collector_keeps_evaluation_initial_states_even_if_nominal_failed(self):
        proto = get_preset("smolvla_smoke")
        env = SimpleNamespace(seed=lambda _: None, close=lambda: None)
        task = SimpleNamespace(name="pick_bowl", language="pick up the bowl")
        calls = []

        def rollout(*args, meta, instruction):
            calls.append(dict(meta))
            ep = synthetic_episode(meta["split"], meta["init_id"], meta["shift"],
                                   success=meta["init_id"] % 2 == 0)
            ep.meta.update(meta)
            return ep

        with tempfile.TemporaryDirectory() as folder, \
             patch("fdlib.paper.collect.setup_task", return_value=(env, task, None, None, np.arange(10))), \
             patch("fdlib.paper.collect.run_episode", side_effect=rollout):
            cell = collect_task(proto, "smolvla", "libero_spatial", 0, 0, Path(folder),
                                build_cfg(proto), None, device="cpu", verbose=False)
            n_calls = len(calls)
            resumed = collect_task(proto, "smolvla", "libero_spatial", 0, 0, Path(folder),
                                   build_cfg(proto), None, device="cpu", verbose=False)
            self.assertEqual(len(calls), n_calls)
            self.assertEqual(cell, resumed)
        expected = set(cell["initial_state_groups"]["eval"])
        for shift in proto.applicable_shifts("smolvla"):
            self.assertEqual({m["init_id"] for m in calls if m["shift"] == shift}, expected)

    def test_cli_plan_contains_official_model_and_all_four_shifts(self):
        args = build_parser().parse_args(["plan", "--preset", "smolvla_smoke", "--n-fit", "3"])
        proto = _proto(args)
        plan = build_plan(proto)
        self.assertEqual(proto.n_fit, 3)
        self.assertEqual(plan["smolvla"]["checkpoint"], "lerobot/smolvla_libero")
        self.assertIn("paraphrase", plan["policy_shift_matrix"]["smolvla"])
        self.assertFalse(proto.include_supervised_baselines)

    def test_cached_episodes_to_analysis_and_tables(self):
        with tempfile.TemporaryDirectory() as folder:
            proto = get_preset("smolvla_smoke", out_root=folder, density="gaussian", alarm_window=1)
            eps = [synthetic_episode("fit", i, offset=i * 0.03) for i in range(2)]
            eps += [synthetic_episode("cal", i + 2, offset=i * 0.002) for i in range(20)]
            eps += [synthetic_episode("eval", i + 22, offset=0.02) for i in range(2)]
            for shift in proto.applicable_shifts("smolvla"):
                eps += [synthetic_episode("eval", 22, shift, False, offset=2.0),
                        synthetic_episode("eval", 23, shift, True, offset=0.03)]
            run_dir = proto.run_dir("smolvla", "libero_spatial", 0)
            run_dir.mkdir(parents=True)
            for i, ep in enumerate(eps):
                for k in (2, 4, 8, 16):
                    ep.raw[f"act_std_k{k}"] = ep.raw["act_std"] * (1 + .01 * k)
                ep.meta["npz"] = f"episode_{i}.npz"
                save_episode(run_dir / ep.meta["npz"], ep)
            manifest = {"policy": "smolvla", "suite": "libero_spatial", "seed": 0,
                        "status": "complete",
                        "episodes": [{**e.meta, "success": e.success} for e in eps], "cells": []}
            (run_dir / "manifest.json").write_text(json.dumps(manifest))
            report = analyze_run(proto, "smolvla", "libero_spatial", 0, device="cpu")
            self.assertEqual((report["n_fit"], report["n_cal"], report["n_holdout"]), (2, 20, 2))
            self.assertTrue(all(c["ensemble"] is None for c in report["cells"].values()))
            self.assertIn("early_detection_rate", report["cells"]["paraphrase"]["signals"]["obs_density"])
            tables = aggregate_all(proto)
            rendered = render_all(tables)
            self.assertIn("SmolVLA", rendered["table2"])
            self.assertIn("Ens. (sup.)", rendered["table2"])
            self.assertEqual(tables["table1"]["status"]["smolvla"], "ok")
            ablations = ablate_run(proto, "smolvla", "libero_spatial", 0, device="cpu")
            self.assertEqual({r["setting"] for r in ablations if r["factor"] == "samples"},
                             {"2", "4", "8", "16"})
            self.assertFalse(any(r["factor"] == "n_cal" for r in ablations))
            self.assertTrue(all(r["suite"] == "libero_spatial" and r["seed"] == 0 for r in ablations))

    def test_ensemble_late_alarms_are_not_counted_as_early(self):
        from fdlib.scoring import SIGNALS
        signal = {"lead_times": {"last_contact": [-10, 5],
                                 "progress_stall": [], "fixed_T50": []}}
        rep = {"policy": "smolvla", "cells": {"appearance": {
            "n_fail": 2, "signals": {s: signal for s in SIGNALS},
            "ensemble": {"tpr": 1.0, "lead_median": {"last_contact": -2.5},
                         "lead_times": {"last_contact": [-10, 5]}}}}}
        result = build_tab4(get_preset("smolvla_smoke"), [rep])["policies"]["smolvla"]["ensemble"]
        self.assertEqual(result["early"], 0.5)
        self.assertEqual(result["tpr"], 1.0)
        self.assertEqual(result["median"], -2.5)


if __name__ == "__main__":
    unittest.main()
