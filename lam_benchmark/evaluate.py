"""CLI entrypoint for building manifests, extracting LAM features, and scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .adapter import extract_features, load_adapter, load_feature_cache
from .manifest import build_manifest, load_manifest
from .metrics import evaluate_latents, format_markdown_report


def _parse_json_kwargs(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--adapter-kwargs must be a JSON object")
    return parsed


def cmd_build_manifest(args: argparse.Namespace) -> None:
    manifest = build_manifest(
        dataset_root=args.dataset_root,
        out_dir=args.out_dir,
    )
    meta = manifest.meta
    print(
        f"Manifest saved to {Path(args.out_dir).resolve()} (protocol v{meta['protocol_version']}, embodiment={meta['embodiment']})\n"
        f"  sources={meta['num_source_episodes']}, episodes={meta['num_total_episodes']}, "
        f"active_chunks={meta['num_samples']} (active_ratio={meta['active_chunk_ratio']:.1%})\n"
        f"  chunk_size={meta['chunk_size']}, stride={meta['sample_stride']}, "
        f"action_space={meta['action_space']} ({len(meta['action_dim_names'])}D), "
        f"n_folds={meta['n_folds']}, sha256={meta['manifest_sha256'][:12]}"
    )


def cmd_extract(args: argparse.Namespace) -> None:
    adapter = load_adapter(args.adapter, _parse_json_kwargs(args.adapter_kwargs))
    out_path = extract_features(
        adapter=adapter,
        dataset_root=args.dataset_root,
        manifest_dir=args.manifest_dir,
        output_path=args.out,
        batch_size=args.batch_size,
        show_progress=not args.no_progress,
    )
    print(f"Saved LAM feature cache to {out_path.resolve()}")


def cmd_score(args: argparse.Namespace) -> None:
    manifest = load_manifest(args.manifest_dir)
    latents, tokens, feature_meta = load_feature_cache(args.features, manifest)
    model_name = args.model_name or feature_meta.get("adapter_name") or Path(args.features).stem

    report = evaluate_latents(
        manifest,
        latents,
        tokens=tokens,
        model_name=model_name,
        feature_meta=feature_meta,
    )
    md = format_markdown_report(report)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    md_path.write_text(md, encoding="utf-8")

    print(md)
    print(f"Saved detailed JSON report to {json_path.resolve()}")
    print(f"Saved Markdown report to {md_path.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LAM OOD Benchmark CLI (Pillar 1: Rel-L2 + Pillar 3: OOD Cumulative Action MSE Probe)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. build-manifest (all protocol parameters are frozen in lam_benchmark/protocol.py)
    p_man = sub.add_parser("build-manifest", help="Build frozen-protocol 5-fold manifest & cumulative chunk actions.")
    p_man.add_argument("--dataset-root", type=Path, required=True, help="Path to LeRobot v3 dataset directory.")
    p_man.add_argument("--out-dir", type=Path, required=True, help="Output directory for manifest.npz & manifest_meta.json.")
    p_man.set_defaults(func=cmd_build_manifest)

    # 2. extract
    p_ext = sub.add_parser("extract", help="Extract & cache latent action vectors using a BaseLAMAdapter.")
    p_ext.add_argument("--dataset-root", type=Path, required=True)
    p_ext.add_argument("--manifest-dir", type=Path, required=True)
    p_ext.add_argument("--adapter", type=str, required=True, help="'pkg.mod:ClassName' or '/path/to/file.py:ClassName'.")
    p_ext.add_argument("--adapter-kwargs", type=str, default=None, help="Optional JSON dict passed to adapter __init__.")
    p_ext.add_argument("--out", type=Path, required=True, help="Output .npz path for cached features.")
    p_ext.add_argument("--batch-size", type=int, default=32)
    p_ext.add_argument("--no-progress", action="store_true")
    p_ext.set_defaults(func=cmd_extract)

    # 3. score
    p_sc = sub.add_parser("score", help="Score cached LAM features on Pillar 1 (Rel-L2) and Pillar 3 (2-Layer MLP Probe).")
    p_sc.add_argument("--manifest-dir", type=Path, required=True)
    p_sc.add_argument("--features", type=Path, required=True, help="Path to .npz feature cache.")
    p_sc.add_argument("--out-dir", type=Path, required=True, help="Output directory for report.json & report.md.")
    p_sc.add_argument("--model-name", type=str, default=None, help="Override display name in report.")
    p_sc.set_defaults(func=cmd_score)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
