#!/usr/bin/env python3
"""GOReasoner: Batch evidence-grounded GO term verification with dynamic propagation.

Implements Stage 2 (Reason) of the GOReasoner framework:
  1. Evaluates candidate protein-GO pairs against retrieved literature using GOExplainer.
  2. Computes calibrated Judgement-Reason Joint (JRJ) confidence scores.
  3. Applies Ontology-Aware Dynamic Propagation (DPP) over the GO DAG to enforce
     true-path consistency and reduce redundant LLM calls (can be disabled via
     --no_propagation for ablation).

Outputs three files derived from --output_file stem:
  - <stem>.txt  : Tab-separated predictions (proid<TAB>goid<TAB>signed_jrj_score)
  - <stem>.json : Structured JSON with binary verdicts, evidence spans, reasons, and JRJ scores
  - <stem>.npy  : Cached token logprobs and token IDs for fast resume / re-scoring
"""

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="GOReasoner: Evidence-grounded GO verification with dynamic propagation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="Path to input JSON dataset (e.g., testdata/SP2024/mf_with_desc.json)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Output path (.txt or .json stem); writes <stem>.txt, <stem>.json, and <stem>.npy",
    )
    parser.add_argument(
        "--domain",
        type=str,
        required=True,
        choices=["mf", "bp", "cc"],
        help="Gene Ontology domain (mf, bp, or cc)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="whitneyyan0122/GOExplainer-Qwen3-8B",
        help="Hugging Face model ID or local path to GOExplainer checkpoint",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=None,
        help="Optional path to LoRA adapter weights",
    )
    parser.add_argument(
        "--ontology_path",
        type=str,
        default="./src/ontology/go-basic.obo",
        help="Path to GO ontology OBO file",
    )
    parser.add_argument(
        "--go_definitions",
        type=str,
        default="./dependency_file/go.npy",
        help="Path to GO term definition dictionary (.npy)",
    )
    parser.add_argument(
        "--proid2name",
        type=str,
        default="./dependency_file/proid2name_2024.npy",
        help="Path to UniProt ID -> protein name mapping (.npy); falls back to proid if absent",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="Optional CUDA_VISIBLE_DEVICES value (e.g., 0)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Number of GO candidates scored per vLLM batch",
    )
    parser.add_argument(
        "--max_model_len",
        type=int,
        default=8192,
        help="Maximum sequence length for vLLM engine",
    )
    parser.add_argument(
        "--gpu_memory_utilization",
        type=float,
        default=0.85,
        help="Fraction of GPU VRAM reserved by vLLM",
    )
    parser.add_argument(
        "--jrj_gamma",
        type=float,
        default=0.7,
        help="JRJ weight gamma on judgement confidence P_j (paper default: 0.7)",
    )
    parser.add_argument(
        "--jrj_min_k_ratio",
        type=float,
        default=0.4,
        help="JRJ bottom-k%% ratio of reasoning tokens (paper default: 0.4)",
    )
    parser.add_argument(
        "--no_propagation",
        action="store_true",
        help="Disable Dynamic Propagation (DPP) and score every candidate directly",
    )
    parser.add_argument(
        "--cache_path",
        type=str,
        default=None,
        help="Optional explicit .npy logprob cache path (defaults to <output_stem>.npy)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    return parser.parse_args()


def _derive_output_paths(output_file: str, cache_path: Optional[str]) -> Tuple[str, str, str, str]:
    stem = output_file
    for ext in (".txt", ".json", ".jsonl", ".npy"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
            break
    txt_path = f"{stem}.txt"
    json_path = f"{stem}.json"
    jsonl_path = f"{stem}.jsonl"
    npy_path = cache_path if cache_path else f"{stem}.npy"
    return txt_path, json_path, jsonl_path, npy_path


def _extract_candidates(item: Dict) -> Tuple[List[str], List[str], bool]:
    """Extract candidate GO IDs and optional ground-truth positive labels."""
    go_list: List[str] = []
    true_go: List[str] = []
    has_labels = False

    if item.get("go"):
        first = item["go"][0]
        if isinstance(first, dict) and "goid" in first:
            go_list = [entry["goid"] for entry in item["go"] if entry.get("goid")]
            has_labels = any("label" in entry for entry in item["go"])
            true_go = [entry["goid"] for entry in item["go"] if entry.get("label") is True]
        elif isinstance(first, dict):
            go_list = [next(iter(entry.keys())) for entry in item["go"] if entry]
            has_labels = True
            true_go = [
                next(iter(entry.keys()))
                for entry in item["go"]
                if entry and next(iter(entry.values())) is True
            ]
    elif item.get("goids"):
        go_list = list(dict.fromkeys(item["goids"]))
        true_go = list(go_list)

    return go_list, true_go, has_labels


def compute_metrics(true_go: List[str], pred_go: List[str]) -> Dict[str, float]:
    true_set = set(true_go)
    pred_set = set(pred_go)
    tp = len(true_set & pred_set)
    fp = len(pred_set - true_set)
    fn = len(true_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def main() -> None:
    args = _parse_args()

    # Configure GPU visibility before importing torch / vllm
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import numpy as np
    from tqdm import tqdm

    random.seed(args.seed)
    np.random.seed(args.seed)

    # Ensure repo root is on sys.path
    repo_root = os.path.dirname(os.path.abspath(__file__))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from src.GOExplainer import GOExplainer
    from src.ontology.utils import GeneOntology
    from src.propagation import GOPropagator

    txt_path, json_path, jsonl_path, npy_path = _derive_output_paths(
        args.output_file, args.cache_path
    )
    out_dir = os.path.dirname(os.path.abspath(txt_path))
    os.makedirs(out_dir, exist_ok=True)

    start_time = time.time()

    print(f"Loading GO ontology from {args.ontology_path}...")
    ontology = GeneOntology(args.ontology_path)

    print(f"Loading GO definitions from {args.go_definitions}...")
    go_definitions: Dict[str, str] = np.load(args.go_definitions, allow_pickle=True).item()

    proid2name: Dict[str, str] = {}
    if args.proid2name and os.path.exists(args.proid2name):
        print(f"Loading protein name mapping from {args.proid2name}...")
        proid2name = np.load(args.proid2name, allow_pickle=True).item()
    else:
        print("Protein name mapping not found; falling back to protein IDs.")

    print(f"Initializing GOExplainer model from {args.model_path}...")
    explainer = GOExplainer(
        model_path=args.model_path,
        lora_path=args.lora_path,
        proid2name=proid2name,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        jrj_gamma=args.jrj_gamma,
        jrj_min_k_ratio=args.jrj_min_k_ratio,
        seed=args.seed,
    )

    if os.path.exists(npy_path):
        explainer.load_cache(npy_path)

    propagator = GOPropagator(ontology)

    with open(args.input_file, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    mode_str = "direct (no DPP)" if args.no_propagation else "dynamic propagation (DPP)"
    print(f"Running GOReasoner on {len(dataset)} proteins | domain={args.domain} | mode={mode_str}")

    if os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    all_results: List[Dict] = []
    total_tp = total_fp = total_fn = 0
    total_candidates = 0
    total_llm_calls = 0
    any_labels = False

    try:
        with open(txt_path, "w", encoding="utf-8") as wf:
            for item in tqdm(dataset, desc=f"GOReasoner ({args.domain})"):
                proid = item["proid"]
                statement = item.get("desc", "")
                if len(statement) < 10:
                    continue

                go_list, true_go, has_labels = _extract_candidates(item)
                if not go_list:
                    continue
                any_labels = any_labels or has_labels

                if args.no_propagation:
                    valid_gos = list(
                        dict.fromkeys(
                            g for g in go_list if g in ontology and go_definitions.get(g)
                        )
                    )
                    score_dict, reason_dict = explainer.get_score(
                        protein_id=proid,
                        statement=statement,
                        domain=args.domain,
                        go_list=valid_gos,
                        go_definitions=go_definitions,
                        batch_size=args.batch_size,
                    )
                    total_candidates += len(valid_gos)
                    total_llm_calls += len(valid_gos)
                else:
                    score_dict, reason_dict, (n_cand, n_calls) = propagator.propagate_scores(
                        protein_id=proid,
                        statement=statement,
                        domain=args.domain,
                        go_term_list=go_list,
                        scorer=explainer,
                        go_definitions=go_definitions,
                        batch_size=args.batch_size,
                    )
                    total_candidates += n_cand
                    total_llm_calls += n_calls

                preds = []
                pred_positives = []
                for goid, score in sorted(score_dict.items(), key=lambda x: (-x[1], x[0])):
                    wf.write(f"{proid}\t{goid}\t{score}\n")
                    answer = reason_dict.get(goid, f"{goid}\tFalse\tError")
                    preds.append(
                        {
                            "goid": goid,
                            "answer": answer,
                            "label": goid in true_go,
                            "DIG_score": float(score),
                        }
                    )
                    if score > 0:
                        pred_positives.append(goid)

                preds.sort(key=lambda x: x["DIG_score"], reverse=True)
                record = {"proid": proid, "preds": preds}
                all_results.append(record)

                with open(jsonl_path, "a", encoding="utf-8") as jf:
                    jf.write(json.dumps(record, ensure_ascii=False) + "\n")

                if has_labels:
                    m = compute_metrics(true_go, pred_positives)
                    total_tp += int(m["tp"])
                    total_fp += int(m["fp"])
                    total_fn += int(m["fn"])

    except Exception as exc:
        print(f"Error during inference: {exc}", file=sys.stderr)
        explainer.save_cache(npy_path)
        print(f"Saved partial cache to {npy_path}", file=sys.stderr)
        raise

    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(all_results, jf, indent=2, ensure_ascii=False)

    if os.path.exists(jsonl_path):
        os.remove(jsonl_path)

    explainer.save_cache(npy_path)

    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("GOReasoner Inference Complete")
    print("=" * 60)
    print(f"Proteins processed : {len(all_results)}")
    if total_candidates > 0:
        reduction = (1.0 - total_llm_calls / total_candidates) * 100.0
        print(
            f"Candidate calls    : {total_llm_calls} / {total_candidates} "
            f"(reduction: {reduction:.1f}%)"
        )
    if any_labels and (total_tp + total_fp + total_fn) > 0:
        micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
        print(f"Candidate Micro-P  : {micro_p:.4f}")
        print(f"Candidate Micro-R  : {micro_r:.4f}")
        print(f"Candidate Micro-F1 : {micro_f1:.4f}")
    print(f"Elapsed time       : {elapsed:.1f}s")
    print(f"Scores (TSV)       : {txt_path}")
    print(f"Details (JSON)     : {json_path}")
    print(f"Logprobs cache     : {npy_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
