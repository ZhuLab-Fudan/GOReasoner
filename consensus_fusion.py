#!/usr/bin/env python3
"""Consensus Fusion (Stage 3: Refine) for GOReasoner.

Combines upstream AFP initial predictor scores f_init(x) in [0, 1] with
GOExplainer JRJ evidence scores f_exp(x) = (signed_jrj + 1) / 2 in [0, 1]:

    S(x) = 1 - (1 - f_init(x)) * (1 - alpha * f_exp(x))

Recommended settings from the paper:
  - Text-initialized benchmarks (GOR2023, SP2024, GOAgent): --alpha 1.0
  - Sparse-literature sequence-initialized benchmark (TR2024): --alpha 0.5 --neutralize_no

Supports both single-file mode (--init_res, --refine_res, --output) and
multi-domain directory mode (--init_dir, --refine_dir, --output_dir).
"""

import argparse
import json
import os
from collections import defaultdict
from typing import Dict, Tuple


def load_init_scores(init_path: str) -> Dict[str, Dict[str, float]]:
    """Load initial AFP predictor scores from a TSV/whitespace file."""
    scores: Dict[str, Dict[str, float]] = defaultdict(dict)
    with open(init_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 3:
                proid, goid, val = parts[0], parts[1], float(parts[2])
                scores[proid][goid] = val
    return scores


def load_refine_scores(
    refine_path: str,
    neutralize_no: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Load signed JRJ scores in [-1, 1] from a GOReasoner JSON or TSV file."""
    scores: Dict[str, Dict[str, float]] = defaultdict(dict)

    if refine_path.endswith(".json"):
        with open(refine_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            proid = item["proid"]
            preds = item.get("preds", item.get("predictions", []))
            for pred in preds:
                goid = pred["goid"]
                s = float(pred.get("DIG_score", pred.get("score", 0.0)))
                answer = str(pred.get("answer", ""))
                if neutralize_no and "\tNo" in answer:
                    s = 0.0
                scores[proid][goid] = s
    else:
        with open(refine_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 3:
                    proid, goid, val = parts[0], parts[1], float(parts[2])
                    scores[proid][goid] = val

    return scores


def fuse_predictions(
    init_path: str,
    refine_path: str,
    output_path: str,
    alpha: float = 1.0,
    neutralize_no: bool = False,
    keep_unmatched: bool = False,
    verdict_threshold: float = 0.5,
) -> Tuple[int, int]:
    """Fuse one pair of initial and GOExplainer prediction files."""
    init_scores = load_init_scores(init_path)
    refine_scores = load_refine_scores(refine_path, neutralize_no=neutralize_no)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    n_proteins = 0
    n_pairs = 0

    with open(output_path, "w", encoding="utf-8") as wf:
        for proid, go_map in init_scores.items():
            has_refine = proid in refine_scores and len(refine_scores[proid]) > 0
            if not has_refine and not keep_unmatched:
                continue

            n_proteins += 1
            for goid, s_init in go_map.items():
                s_jrj = refine_scores[proid].get(goid, 0.0) if has_refine else 0.0
                f_exp = (s_jrj + 1.0) * 0.5
                s_fused = 1.0 - (1.0 - s_init) * (1.0 - alpha * f_exp)
                status = "True" if s_jrj >= verdict_threshold else "False"
                wf.write(
                    f"{proid}\t{goid}\t{s_fused:.6f}\t{status}\t"
                    f"{s_jrj:.6f}\t{s_init:.6f}\n"
                )
                n_pairs += 1

    return n_proteins, n_pairs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GOReasoner Stage 3: Consensus Fusion of initial AFP and GOExplainer scores",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # Single-file mode
    parser.add_argument("--init_res", type=str, default=None, help="Initial predictor TSV file")
    parser.add_argument(
        "--refine_res",
        type=str,
        default=None,
        help="GOExplainer output file (.json or .txt)",
    )
    parser.add_argument("--output", type=str, default=None, help="Output fused prediction TSV file")

    # Directory mode
    parser.add_argument("--init_dir", type=str, default=None, help="Directory of <domain>.txt initial files")
    parser.add_argument("--refine_dir", type=str, default=None, help="Directory of <domain>.json/.txt refine files")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for fused files")
    parser.add_argument(
        "--domains",
        nargs="+",
        default=["mf", "bp", "cc"],
        choices=["mf", "bp", "cc"],
        help="Domains to fuse in directory mode",
    )

    # Fusion hyperparameters
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Weight on GOExplainer score (1.0 for GOR2023/SP2024/GOAgent; 0.5 for TR2024)",
    )
    parser.add_argument(
        "--neutralize_no",
        action="store_true",
        help="Neutralize insufficient-evidence (	No) entries to signed score 0.0 (recommended for TR2024)",
    )
    parser.add_argument(
        "--keep_unmatched",
        action="store_true",
        help="Retain proteins present in init_res even if absent from refine_res",
    )

    args = parser.parse_args()

    if args.init_res and args.refine_res and args.output:
        n_pro, n_pairs = fuse_predictions(
            init_path=args.init_res,
            refine_path=args.refine_res,
            output_path=args.output,
            alpha=args.alpha,
            neutralize_no=args.neutralize_no,
            keep_unmatched=args.keep_unmatched,
        )
        print(
            f"Fused {n_pro} proteins ({n_pairs} protein-GO pairs) "
            f"[alpha={args.alpha}, neutralize_no={args.neutralize_no}] -> {args.output}"
        )
        return

    if args.init_dir and args.refine_dir and args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        for domain in args.domains:
            init_path = os.path.join(args.init_dir, f"{domain}.txt")
            refine_json = os.path.join(args.refine_dir, f"{domain}.json")
            refine_txt = os.path.join(args.refine_dir, f"{domain}.txt")
            refine_path = refine_json if os.path.exists(refine_json) else refine_txt
            out_path = os.path.join(args.output_dir, f"{domain}_consensus.txt")

            if not os.path.exists(init_path):
                print(f"Skipping {domain}: missing {init_path}")
                continue
            if not os.path.exists(refine_path):
                print(f"Skipping {domain}: missing {refine_json} or {refine_txt}")
                continue

            n_pro, n_pairs = fuse_predictions(
                init_path=init_path,
                refine_path=refine_path,
                output_path=out_path,
                alpha=args.alpha,
                neutralize_no=args.neutralize_no,
                keep_unmatched=args.keep_unmatched,
            )
            print(f"[{domain}] Fused {n_pro} proteins ({n_pairs} pairs) -> {out_path}")
        return

    parser.error(
        "Provide either (--init_res, --refine_res, --output) for single-file mode "
        "or (--init_dir, --refine_dir, --output_dir) for directory mode."
    )


if __name__ == "__main__":
    main()
