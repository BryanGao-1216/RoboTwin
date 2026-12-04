"""Unit tests for lam_benchmark (geometry, manifest, adapter cache, Pillar 1 & Pillar 3)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lam_benchmark.adapter import (  # noqa: E402
    BaseLAMAdapter,
    _normalize_adapter_output,
    load_adapter,
    load_feature_cache,
    save_feature_cache,
)
from lam_benchmark.dataset import EpisodeTableData  # noqa: E402
from lam_benchmark.geometry import (  # noqa: E402
    compute_active_motion_mask,
    compute_cumulative_action,
    gripper_delta_to_class,
    matrix_to_rotvec,
    relative_rotvec,
    rotvec_to_matrix,
)
from lam_benchmark.manifest import (  # noqa: E402
    build_manifest_from_tables,
    load_manifest,
)
from lam_benchmark.metrics import (  # noqa: E402
    evaluate_latents,
    format_markdown_report,
)


STATE_NAMES_14D = [
    "left_x", "left_y", "left_z", "left_rx", "left_ry", "left_rz", "left_gripper",
    "right_x", "right_y", "right_z", "right_rx", "right_ry", "right_rz", "right_gripper",
]
JOINT_NAMES_14D = [f"left_joint_{i}" for i in range(7)] + [f"right_joint_{i}" for i in range(7)]


def _make_synthetic_dataset(
    n_tasks: int = 2,
    sources_per_task: int = 10,
    frames_per_ep: int = 90,
    embodiment: str = "aloha_agilex",
):
    rng = np.random.default_rng(123)
    perts = ["baseline", "background", "lighting", "appearance", "camera_static", "combined", "combined_cam"]
    tasks = [f"task_{i}" for i in range(n_tasks)]

    pairing = []
    episodes = {}
    ep_idx = 0
    global_cursor = 0

    for t_name in tasks:
        for s_i in range(sources_per_task):
            source_id = f"bench_same/{t_name}/{embodiment}/data/episode_{s_i:07d}"
            # Smooth random dual-arm trajectory with an initial idle segment (first 25% frames)
            t = np.linspace(0.0, 1.0, frames_per_ep)
            states = np.zeros((frames_per_ep, 14), dtype=np.float32)

            dir_l1 = rng.uniform(-0.15, 0.15, size=3)
            dir_l2 = rng.uniform(-0.15, 0.15, size=3)
            dir_r1 = rng.uniform(-0.15, 0.15, size=3)
            dir_r2 = rng.uniform(-0.15, 0.15, size=3)
            rot_l1 = rng.uniform(-0.8, 0.8, size=3)
            rot_l2 = rng.uniform(-0.5, 0.5, size=3)
            rot_r1 = rng.uniform(-0.8, 0.8, size=3)
            rot_r2 = rng.uniform(-0.5, 0.5, size=3)
            active_t = np.clip((t - 0.25) / 0.75, 0.0, 1.0)
            s1 = np.sin(np.pi * active_t)[:, None]
            s2 = np.sin(2.0 * np.pi * active_t)[:, None]

            states[:, 0:3] = active_t[:, None] * dir_l1[None, :] + s1 * dir_l2[None, :]
            states[:, 3:6] = active_t[:, None] * rot_l1[None, :] + s2 * rot_l2[None, :]
            states[:, 6] = np.where(active_t > rng.uniform(0.3, 0.7), 0.0, 1.0)
            states[:, 7:10] = active_t[:, None] * dir_r1[None, :] + s1 * dir_r2[None, :]
            states[:, 10:13] = active_t[:, None] * rot_r1[None, :] + s2 * rot_r2[None, :]
            states[:, 13] = np.where(active_t > rng.uniform(0.3, 0.7), 0.0, 1.0)

            base_ep_idx = ep_idx
            mid = frames_per_ep // 2
            primitives = [
                {"index": 0, "arms": ["left"], "actions": ["left:move"], "start_frame": 0, "end_frame": mid - 1},
                {"index": 1, "arms": ["left"], "actions": ["left:move", "left:close"], "start_frame": mid, "end_frame": frames_per_ep - 1},
            ]
            for p_name in perts:
                vdiff_mae = {
                    "baseline": 0.0, "lighting": 12.0, "background": 28.0,
                    "appearance": 35.0, "camera_static": 45.0, "combined": 60.0, "combined_cam": 70.0,
                }[p_name]
                pairing.append({
                    "subset": "exact_replay",
                    "embodiment": embodiment,
                    "episode_index": ep_idx,
                    "baseline_episode_index": base_ep_idx,
                    "source_episode_id": source_id,
                    "source_episode_index": s_i,
                    "task": t_name,
                    "perturbation": p_name,
                    "primitive_segments": primitives,
                    "visual_diff_check": (
                        {"cam_head": {"mean_abs_rgb_diff": vdiff_mae, "psnr_db": 30.0 - 0.2 * vdiff_mae}}
                        if p_name != "baseline" else {}
                    ),
                })
                fr = np.arange(frames_per_ep, dtype=np.int64)
                gl = np.arange(global_cursor, global_cursor + frames_per_ep, dtype=np.int64)
                episodes[ep_idx] = EpisodeTableData(
                    episode_index=ep_idx,
                    global_indices=gl,
                    frame_indices=fr,
                    states=states.copy(),
                    task_index=0,
                )
                global_cursor += frames_per_ep
                ep_idx += 1

    return pairing, episodes


class TestGeometry(unittest.TestCase):
    def test_so3_roundtrip_and_non_commuting_composition(self):
        rng = np.random.default_rng(0)
        # Include zero, tiny, random, and near-pi rotation vectors
        vecs = np.vstack([
            np.zeros((1, 3)),
            np.array([[1e-9, -2e-9, 5e-10]]),
            rng.uniform(-1.5, 1.5, size=(20, 3)),
            np.array([[np.pi - 1e-5, 0.0, 0.0], [0.0, -(np.pi - 2e-5), 0.0]]),
        ])
        mats = rotvec_to_matrix(vecs)
        # Verify orthogonality & det == +1
        ident = np.einsum("nij,nkj->nik", mats, mats)
        np.testing.assert_allclose(ident, np.broadcast_to(np.eye(3), ident.shape), atol=1e-6)
        dets = np.linalg.det(mats)
        np.testing.assert_allclose(dets, np.ones_like(dets), atol=1e-6)

        recovered = matrix_to_rotvec(mats)
        mats_rec = rotvec_to_matrix(recovered)
        np.testing.assert_allclose(mats_rec, mats, atol=1e-5)

        # Non-commuting 90 deg X then 90 deg Y: R_end @ R_start^T exact check
        r_start = np.array([[np.pi / 2, 0.0, 0.0]])
        R_start = rotvec_to_matrix(r_start)[0]
        R_step = rotvec_to_matrix(np.array([0.0, np.pi / 2, 0.0]))
        R_end = R_step @ R_start
        r_end = matrix_to_rotvec(R_end)[None, :]
        rel = relative_rotvec(r_start, r_end)[0]
        np.testing.assert_allclose(rel, [0.0, np.pi / 2, 0.0], atol=1e-6)

    def test_cumulative_action_and_active_filter(self):
        states = np.zeros((10, 14), dtype=np.float32)
        # Frames 0..4 completely idle; frames 4..9 move left X by +0.10m, rot Z by 0.5 rad, gripper 1 -> 0
        states[5:, 0] = np.linspace(0.02, 0.10, 5)
        states[5:, 5] = np.linspace(0.1, 0.5, 5)
        states[5:, 6] = np.linspace(0.8, 0.0, 5)
        states[:5, 6] = 1.0

        starts = np.array([0, 4])
        ends = np.array([4, 9])
        cum = compute_cumulative_action(states, starts, ends)
        self.assertEqual(cum.shape, (2, 14))
        np.testing.assert_allclose(cum[0], np.zeros(14), atol=1e-6)
        np.testing.assert_allclose(cum[1, 0], 0.10, atol=1e-5)
        np.testing.assert_allclose(cum[1, 5], 0.50, atol=1e-5)
        np.testing.assert_allclose(cum[1, 6], -1.0, atol=1e-5)

        active = compute_active_motion_mask(cum)
        self.assertEqual(active.tolist(), [False, True])

        cls = gripper_delta_to_class(np.array([[-1.0, 0.0], [0.0, 1.0], [-0.51, 0.51], [-0.49, 0.49]]))
        np.testing.assert_array_equal(cls, np.array([[0, 1], [1, 2], [0, 2], [1, 1]]))


class TestManifestAndMetrics(unittest.TestCase):
    def setUp(self):
        self.pairing, self.episodes = _make_synthetic_dataset(n_tasks=2, sources_per_task=10, frames_per_ep=90)

    def test_manifest_stratification_pairing_and_reload(self):
        # Non-aloha_agilex embodiment must be strictly rejected
        bad_pairing, bad_episodes = _make_synthetic_dataset(n_tasks=1, sources_per_task=5, embodiment="piper_piper")
        with self.assertRaises(ValueError):
            build_manifest_from_tables(bad_pairing, bad_episodes)

        with tempfile.TemporaryDirectory() as tmp:
            m = build_manifest_from_tables(
                self.pairing, self.episodes,
                out_dir=tmp,
            )
            self.assertEqual(m.meta["embodiment"], "aloha_agilex")
            self.assertEqual(m.meta["chunk_size"], 15)
            self.assertEqual(m.meta["sample_stride"], 5)
            self.assertEqual(m.meta["action_space"], "cartesian")
            self.assertEqual(m.meta["n_folds"], 5)
            # Legacy camera_static / combined_cam records must be automatically excluded
            self.assertNotIn("camera_static", m.meta["perturbations"])
            self.assertNotIn("combined_cam", m.meta["perturbations"])
            self.assertEqual(
                set(m.meta["perturbations"]),
                {"baseline", "background", "lighting", "appearance", "combined"},
            )
            # Idle frames (0..5) should be filtered -> active_chunk_ratio < 1.0
            self.assertLess(m.meta["active_chunk_ratio"], 1.0)
            self.assertGreater(m.num_samples, 0)

            # Every perturbation sample must share exact fold & cumulative_action with its paired baseline
            pair = m.baseline_sample_index
            np.testing.assert_array_equal(m.fold, m.fold[pair])
            np.testing.assert_allclose(m.cumulative_action, m.cumulative_action[pair], atol=1e-6)

            # Each task's 10 sources must be split 2 per fold across 5 folds
            for t_idx in range(2):
                t_mask = (m.task_idx == t_idx) & (m.perturbation_idx == 0)
                counts = [len(np.unique(m.source_id_idx[t_mask & (m.fold == f)])) for f in range(5)]
                self.assertEqual(counts, [2, 2, 2, 2, 2])

            reloaded = load_manifest(tmp)
            self.assertEqual(reloaded.manifest_sha256, m.manifest_sha256)
            np.testing.assert_allclose(reloaded.cumulative_action, m.cumulative_action)

    def test_pillar1_and_pillar3_ideal_shortcut_and_collapsed_models(self):
        m = build_manifest_from_tables(self.pairing, self.episodes)
        rng = np.random.default_rng(7)
        Y = m.cumulative_action  # (N, 14)
        Y_norm = (Y - Y.mean(axis=0)) / np.maximum(Y.std(axis=0), 1e-6)
        proj = rng.normal(0.0, 1.0, size=(14, 32)).astype(np.float32)

        # 1. Ideal OOD-invariant LAM: encodes normalized cumulative action identically across all perturbations
        z_ideal = np.tanh(0.35 * (Y_norm @ proj)) + 1.0  # non-zero mean + nonlinear encoding
        tokens_ideal = np.repeat(np.arange(m.num_samples)[:, None] % 64, 4, axis=1)
        tokens_ideal = tokens_ideal[m.baseline_sample_index]
        rep_ideal = evaluate_latents(m, z_ideal, tokens=tokens_ideal, model_name="ideal_lam")
        self.assertEqual(rep_ideal["summary"]["probe"], "mlp_2layer")
        self.assertFalse(rep_ideal["summary"]["is_collapsed"])
        self.assertAlmostEqual(rep_ideal["summary"]["all_ood_rel_l2"], 0.0, places=5)
        self.assertLess(rep_ideal["summary"]["id_mse_norm"], 0.25)
        self.assertLess(rep_ideal["summary"]["all_ood_mse_norm"], 0.25)
        self.assertAlmostEqual(rep_ideal["summary"]["all_ood_mse_gap"], 0.0, places=4)
        self.assertGreater(rep_ideal["summary"]["id_gripper_macro_f1"], 0.85)
        self.assertGreater(rep_ideal["summary"]["all_ood_gripper_macro_f1"], 0.85)
        self.assertEqual(rep_ideal["pillar1_invariance"]["groups"]["all_ood"]["token_match_rate"], 1.0)
        # Ensure R2, MAE, gripper_mse_norm, and c-Sim keys are removed
        base_stats = rep_ideal["pillar3_action_probe"]["per_condition"]["baseline"]
        for removed_key in ("r2", "retention", "pos_mae_mm", "rot_mae_deg", "gripper_mae", "gripper_mse_norm"):
            self.assertNotIn(removed_key, base_stats)
        self.assertIn("gripper_macro_f1", base_stats)
        p1_bg = rep_ideal["pillar1_invariance"]["per_condition"]["background"]
        self.assertNotIn("centered_cosine_sim", p1_bg)
        self.assertIn("rel_l2", p1_bg)

        # 2. Collapsed constant LAM: flagged is_collapsed, rel_l2 is None (not falsely 0.0), mse_norm >= 0.95
        z_const = np.ones((m.num_samples, 32), dtype=np.float32)
        rep_const = evaluate_latents(m, z_const, model_name="collapsed_lam")
        self.assertTrue(rep_const["summary"]["is_collapsed"])
        self.assertIsNone(rep_const["summary"]["all_ood_rel_l2"])
        self.assertGreater(rep_const["summary"]["id_mse_norm"], 0.95)
        # Majority-class collapse on 2+ classes yields low Macro-F1 (< 0.55)
        self.assertLess(rep_const["summary"]["id_gripper_macro_f1"], 0.55)

        # 3. Visual-shortcut LAM: clean on baseline, corrupted on OOD perturbations
        z_short = z_ideal.copy()
        perts = m.meta["perturbations"]
        for p_idx, p_name in enumerate(perts):
            if p_name == "baseline":
                continue
            scale = {"lighting": 0.4, "background": 0.9, "appearance": 1.2, "combined": 2.5}[p_name]
            mask = m.perturbation_idx == p_idx
            z_short[mask] += rng.normal(0.0, scale, size=z_short[mask].shape).astype(np.float32)
        rep_short = evaluate_latents(m, z_short, model_name="shortcut_lam")
        self.assertLess(rep_short["summary"]["id_mse_norm"], 0.25)
        self.assertGreater(rep_short["summary"]["comp_ood_rel_l2"], rep_short["summary"]["app_ood_rel_l2"])
        self.assertGreater(rep_short["summary"]["comp_ood_mse_norm"], rep_short["summary"]["app_ood_mse_norm"])
        self.assertGreater(rep_short["summary"]["all_ood_mse_gap"], 0.25)

        # Markdown report generation sanity check
        md = format_markdown_report(rep_short)
        self.assertIn("LAM OOD Benchmark Report", md)
        self.assertIn("Headline Summary", md)
        self.assertIn("Per-Condition Breakdown", md)
        self.assertIn("Robustness vs. Head RGB Shift", md)

    def test_cli_score_and_feature_cache_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            manifest_dir = tmp_path / "manifest"
            m = build_manifest_from_tables(
                self.pairing, self.episodes,
                out_dir=manifest_dir,
            )
            rng = np.random.default_rng(11)
            Y = m.cumulative_action
            Y_norm = (Y - Y.mean(axis=0)) / np.maximum(Y.std(axis=0), 1e-6)
            z = (Y_norm @ rng.normal(0, 1, size=(14, 24))).astype(np.float32)
            # Append near-zero dead dimensions to verify global RMS scaling does not amplify noise
            dead = rng.normal(0, 1e-4, size=(len(z), 16)).astype(np.float32)
            z = np.concatenate([z, dead], axis=1)
            feat_path = tmp_path / "feats.npz"
            save_feature_cache(
                feat_path, z,
                manifest_sha256=m.manifest_sha256,
                adapter_name="frozen_proto_lam",
                cameras=("observation.images.cam_high",),
            )

            # Verify hash mismatch protection
            with self.assertRaises(ValueError):
                bad_path = tmp_path / "bad.npz"
                save_feature_cache(bad_path, z, manifest_sha256="deadbeef", adapter_name="bad")
                load_feature_cache(bad_path, m)

            # End-to-end CLI score run (all protocol settings frozen)
            out_dir = tmp_path / "results"
            proc = subprocess.run(
                [
                    sys.executable, "-m", "lam_benchmark.evaluate", "score",
                    "--manifest-dir", str(manifest_dir),
                    "--features", str(feat_path),
                    "--out-dir", str(out_dir),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("frozen_proto_lam", proc.stdout)
            report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["summary"]["protocol_version"], "1.0")
            self.assertEqual(report["summary"]["embodiment"], "aloha_agilex")
            self.assertEqual(report["summary"]["action_space"], "cartesian")
            self.assertEqual(report["summary"]["chunk_size"], 15)
            self.assertEqual(report["summary"]["probe"], "mlp_2layer")
            self.assertLess(report["summary"]["all_ood_mse_norm"], 0.15)
            self.assertTrue((out_dir / "report.md").is_file())

    def test_adapter_dynamic_loading_and_output_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter_file = Path(tmp) / "dummy_adapter.py"
            adapter_file.write_text(
                "import numpy as np\n"
                "from lam_benchmark.adapter import BaseLAMAdapter\n"
                "class DummyLAM(BaseLAMAdapter):\n"
                "    name = 'dummy'\n"
                "    def __init__(self, dim=8):\n"
                "        self.dim = dim\n"
                "    def encode_batch(self, batch):\n"
                "        b = len(batch['instructions'])\n"
                "        return {'latent': np.zeros((b, 2, self.dim), dtype=np.float32), 'tokens': np.ones((b, 2), dtype=np.int64)}\n",
                encoding="utf-8",
            )
            adapter = load_adapter(f"{adapter_file}:DummyLAM", {"dim": 6})
            self.assertIsInstance(adapter, BaseLAMAdapter)
            out = adapter.encode_batch({"instructions": ["a", "b", "c"]})
            lat, tok = _normalize_adapter_output(out, batch_size=3)
            self.assertEqual(lat.shape, (3, 12))
            self.assertEqual(tok.shape, (3, 2))

    def test_lapa_demo_checkpoint_load_and_inference(self):
        import torch
        from lam_benchmark.demo.lapa.model import LAPALAQEncoder

        with tempfile.TemporaryDirectory() as tmp:
            # Create a lightweight LAPA LAQ checkpoint with exact official state_dict structure
            # (using smaller dim/depth for fast CPU unit test, plus DDP 'module.' prefix and dummy decoder key)
            ref = LAPALAQEncoder(
                dim=64, quant_dim=16, codebook_size=8,
                image_size=256, patch_size=32,
                spatial_depth=2, temporal_depth=2,
                dim_head=16, heads=4, code_seq_len=4,
            )
            sd = {f"module.{k}": v for k, v in ref.state_dict().items()}
            sd["module.dec_spatial_transformer.dummy_weight"] = torch.zeros(4)
            ckpt_path = Path(tmp) / "laq_openx.pt"
            torch.save(sd, ckpt_path)

            adapter = load_adapter(
                "lam_benchmark.demo.lapa.adapter:LAPAAdapter",
                {"checkpoint": str(ckpt_path), "device": "cpu", "representation": "quantized"},
            )
            self.assertEqual(adapter.model_cfg["codebook_size"], 8)
            self.assertEqual(adapter.model_cfg["code_seq_len"], 4)
            self.assertEqual(adapter.model_cfg["spatial_depth"], 2)

            rng = np.random.default_rng(0)
            # RoboTwin native 240x320 RGB frames -> auto-resized to 256x256
            img_s = rng.integers(0, 256, size=(3, 240, 320, 3), dtype=np.uint8)
            img_e = rng.integers(0, 256, size=(3, 240, 320, 3), dtype=np.uint8)
            img_s[1] = img_s[0]
            img_e[1] = img_e[0]

            batch = {
                "images_start": {"observation.images.cam_high": img_s},
                "images_end": {"observation.images.cam_high": img_e},
                "instructions": ["a", "a", "b"],
                "tasks": ["t", "t", "t"],
                "chunk_size": 15,
                "cameras": ("observation.images.cam_high",),
            }
            out_q = adapter.encode_batch(batch)
            lat_q, tok_q = _normalize_adapter_output(out_q, batch_size=3)
            self.assertEqual(lat_q.shape, (3, 4 * 16))
            self.assertEqual(tok_q.shape, (3, 4))
            # Identical frame pairs must produce identical latents and token IDs
            np.testing.assert_allclose(lat_q[0], lat_q[1], atol=1e-6)
            np.testing.assert_array_equal(tok_q[0], tok_q[1])

            # Pre-quantization representation also works
            adapter_pre = load_adapter(
                "lam_benchmark.demo.lapa.adapter:LAPAAdapter",
                {"checkpoint": str(ckpt_path), "device": "cpu", "representation": "pre_quant"},
            )
            out_e = adapter_pre.encode_batch(batch)
            lat_e, tok_e = _normalize_adapter_output(out_e, batch_size=3)
            self.assertEqual(lat_e.shape, (3, 4 * 16))
            np.testing.assert_array_equal(tok_e, tok_q)

    def test_univla_demo_checkpoint_load_and_inference(self):
        import torch
        from lam_benchmark.demo.univla.model import UniVLAStage2Encoder

        with tempfile.TemporaryDirectory() as tmp:
            # Lightweight Stage-2 checkpoint with exact Lightning `{"state_dict": {"lam.*": ...}}` structure
            ref = UniVLAStage2Encoder(
                dino_dim=64, model_dim=64, latent_dim=16,
                num_latents=16, num_latents_uncontrol=16, num_codes=4,
                enc_blocks=2, num_heads=4,
                dino_patch_size=14, dino_depth=2, dino_num_heads=4,
                dino_num_registers=4, dino_pos_embed_len=37 * 37 + 1,
            )
            # Include `lam.` prefix + dummy unused decoder keys + chunked DINOv2 key test
            sd = {}
            for k, v in ref.state_dict().items():
                if k.startswith("dino_encoder.blocks."):
                    parts = k.split(".")
                    k_chunked = ".".join([parts[0], parts[1], "0", parts[2], *parts[3:]])
                    sd[f"lam.{k_chunked}"] = v
                else:
                    sd[f"lam.{k}"] = v
            sd["lam.decoder.dummy_weight"] = torch.zeros(4)
            ckpt_path = Path(tmp) / "lam-stage-2.ckpt"
            torch.save({"state_dict": sd}, ckpt_path)

            adapter = load_adapter(
                "lam_benchmark.demo.univla.adapter:UniVLAAdapter",
                {"checkpoint": str(ckpt_path), "device": "cpu", "representation": "quantized"},
            )
            self.assertEqual(adapter.model_cfg["num_latents"], 16)
            self.assertEqual(adapter.model_cfg["num_codes"], 4)
            self.assertEqual(adapter.model_cfg["enc_blocks"], 2)
            self.assertEqual(adapter.model_cfg["dino_depth"], 2)

            rng = np.random.default_rng(1)
            img_s = rng.integers(0, 256, size=(3, 240, 320, 3), dtype=np.uint8)
            img_e = rng.integers(0, 256, size=(3, 240, 320, 3), dtype=np.uint8)
            img_s[1] = img_s[0]
            img_e[1] = img_e[0]

            batch = {
                "images_start": {"observation.images.cam_high": img_s},
                "images_end": {"observation.images.cam_high": img_e},
                "instructions": ["a", "a", "b"],
                "tasks": ["t", "t", "t"],
                "chunk_size": 15,
                "cameras": ("observation.images.cam_high",),
            }
            out_q = adapter.encode_batch(batch)
            lat_q, tok_q = _normalize_adapter_output(out_q, batch_size=3)
            self.assertEqual(lat_q.shape, (3, 4 * 16))
            self.assertEqual(tok_q.shape, (3, 4))
            np.testing.assert_allclose(lat_q[0], lat_q[1], atol=1e-6)
            np.testing.assert_array_equal(tok_q[0], tok_q[1])

            for rep in ("pre_quant", "uncontrollable"):
                adp = load_adapter(
                    "lam_benchmark.demo.univla.adapter:UniVLAAdapter",
                    {"checkpoint": str(ckpt_path), "device": "cpu", "representation": rep},
                )
                out_r = adp.encode_batch(batch)
                lat_r, tok_r = _normalize_adapter_output(out_r, batch_size=3)
                self.assertEqual(lat_r.shape, (3, 4 * 16))
                self.assertEqual(tok_r.shape, (3, 4))
                np.testing.assert_allclose(lat_r[0], lat_r[1], atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
