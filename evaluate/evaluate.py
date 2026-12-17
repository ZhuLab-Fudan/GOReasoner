#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CAFA-style weighted F-max (wFmax), Smin, AUROC, and AUPR evaluation suite.

Usage:
    python evaluate/evaluate.py evaluate/config/test_sp.cfg --results results/SP2024/mf_fused.txt
    python evaluate/evaluate.py evaluate/config/test_gor.cfg --results mf.txt bp.txt cc.txt
"""

import argparse
import configparser
import math
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import auc as area_under_curve
from sklearn.metrics import precision_recall_curve, roc_auc_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.ontology.utils import (
    Annotation,
    GeneOntology,
    NS_ID,
    ROOT_TERMS,
    get_label_list,
    get_type_list,
)

__all__ = ["get_term_scores", "get_y", "fmax", "smin", "evaluate"]

RESULT_KEY_WORDS = ("AUTHOR", "MODEL", "KEYWORDS", "ACCURACY", "END")


def _resolve_path(path: Optional[str], cfg_dir: str) -> Optional[str]:
    """Resolve a path from a .cfg file relative to CWD, REPO_ROOT, or cfg_dir."""
    if path is None:
        return None
    if os.path.isabs(path) or os.path.exists(path):
        return path
    repo_candidate = os.path.join(REPO_ROOT, path)
    if os.path.exists(repo_candidate):
        return repo_candidate
    cfg_candidate = os.path.normpath(os.path.join(cfg_dir, path))
    if os.path.exists(cfg_candidate):
        return cfg_candidate
    return repo_candidate


def get_term_scores(res_file: Optional[str], ontology: GeneOntology):
    if res_file is None:
        return None
    term_scores = {ns: defaultdict(dict) for ns in NS_ID}
    with open(res_file, "r", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith(RESULT_KEY_WORDS) or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                pid, go_term, score = parts[0], parts[1], float(parts[2])
            except ValueError:
                continue
            if go_term in ontology:
                term_scores[ontology[go_term].ns][pid][go_term] = score

    for ns in NS_ID:
        for pid in term_scores[ns]:
            term_scores[ns][pid] = ontology.transfer_scores_with_negatives(
                term_scores[ns][pid]
            )
    return term_scores


def fscore(p: float, r: float) -> float:
    return 2.0 * p * r / (p + r) if (p + r) > 0.0 else 0.0


def fmax(term_scores, pro_anno, type_list, ic, n_cuts: int = 500):
    best_fmax = (0.0, 0.0)
    best_prec, best_recall = 0.0, 0.0

    all_scores = []
    for seq in type_list:
        if seq in term_scores:
            all_scores.extend(term_scores[seq].values())

    if not all_scores:
        return best_fmax, best_prec, best_recall, 0, 0

    all_scores_arr = np.asarray(all_scores, dtype=float)
    cuts = np.unique(np.quantile(all_scores_arr, np.linspace(0.0, 1.0, n_cuts + 1)))

    root_set = set(ROOT_TERMS)
    rnum = 0
    predicted_num = 0

    for cut in cuts:
        psum, pnum, rsum, rnum = 0.0, 0, 0.0, 0
        predicted_num = 0

        for seq in type_list:
            if seq in pro_anno and len(pro_anno[seq]) > 1:
                rnum += 1
                if seq in term_scores:
                    predicted_num += 1
                    total, correct = 0.0, 0.0

                    for go_term, score in term_scores[seq].items():
                        if go_term not in root_set and score >= cut:
                            w = ic.get(go_term, 0.0) if ic else 1.0
                            total += w
                            if go_term in pro_anno[seq]:
                                correct += w

                    weighted_true_go = sum(
                        (ic.get(go_term, 0.0) if ic else 1.0)
                        for go_term in pro_anno[seq]
                        if go_term not in root_set
                    )

                    if weighted_true_go > 0:
                        rsum += correct / weighted_true_go
                    if total > 0:
                        pnum += 1
                        psum += correct / total

        if pnum > 0 and rnum > 0:
            prec = psum / pnum
            recall = rsum / rnum
            f1 = fscore(prec, recall)
            if f1 > best_fmax[0]:
                best_fmax = (f1, float(cut))
                best_prec, best_recall = prec, recall

    return best_fmax, best_prec, best_recall, rnum, predicted_num


def smin(term_scores, pro_anno, type_list, ic) -> float:
    if ic is None:
        return 0.0
    best = (float("inf"), 1.0)
    for cut in (c / 100.0 for c in range(101)):
        num, ru, mi = 0, 0.0, 0.0
        for seq in type_list:
            if seq in pro_anno and len(pro_anno[seq]) > 1:
                num += 1
                for func in pro_anno[seq]:
                    if seq not in term_scores or func not in term_scores[seq] or term_scores[seq][func] < cut:
                        ru += ic.get(func, 0.0)
                if seq in term_scores:
                    for func, sc in term_scores[seq].items():
                        if sc >= cut and func not in pro_anno[seq]:
                            mi += ic.get(func, 0.0)
        if num > 0:
            best = min(best, (math.sqrt(ru * ru + mi * mi) / num, cut))
    return best[0] if best[0] != float("inf") else 0.0


def get_y(term_scores, pro_anno, type_list, label_list, top: Optional[int] = 100):
    if top is not None:
        term_scores = {
            pid: dict(sorted(term_scores[pid].items(), key=lambda x: x[1], reverse=True)[:top])
            for pid in term_scores
        }
    y_true, y_pred = [], []
    for pid in type_list:
        if pid not in pro_anno or len(pro_anno[pid]) <= 1:
            continue
        for go_term in label_list:
            y_true.append(1.0 if go_term in pro_anno[pid] else 0.0)
            y_pred.append(
                term_scores[pid][go_term]
                if pid in term_scores and go_term in term_scores[pid]
                else 0.0
            )
    return y_true, y_pred


def evaluate_domain(term_scores, pro_anno, type_list, label_list, ic) -> Dict:
    if not term_scores:
        return {
            "wfmax": 0.0,
            "threshold": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "smin": 0.0,
            "auc": 0.0,
            "aupr": 0.0,
            "n_gold": 0,
            "n_pred": 0,
        }

    (wfmax_val, cut), prec, rec, rnum, pnum = fmax(term_scores, pro_anno, type_list, ic)
    smin_val = smin(term_scores, pro_anno, type_list, ic)

    auc_val, aupr_val = 0.0, 0.0
    try:
        y_true, y_pred = get_y(term_scores, pro_anno, type_list, label_list)
        ranked = sorted(zip(y_pred, y_true), key=lambda x: x[0])
        y_true_r, y_pred_r = zip(*[(y, idx) for idx, (_, y) in enumerate(ranked)])
        p, r, _ = precision_recall_curve(y_true_r, y_pred_r)
        auc_val = float(roc_auc_score(y_true_r, y_pred_r))
        aupr_val = float(area_under_curve(r[1:], p[1:]))
    except Exception:
        pass

    return {
        "wfmax": float(wfmax_val),
        "threshold": float(cut),
        "precision": float(prec),
        "recall": float(rec),
        "smin": float(smin_val),
        "auc": auc_val,
        "aupr": aupr_val,
        "n_gold": rnum,
        "n_pred": pnum,
    }


def evaluate(term_scores, pro_anno, type_list, label_list, ic, domains: Optional[List[str]] = None):
    domains = domains or NS_ID
    return {
        ns: evaluate_domain(
            term_scores[ns], pro_anno[ns], type_list[ns], label_list[ns], ic
        )
        for ns in domains
    }


def print_summary(label: str, metrics_by_ns: Dict[str, Dict]) -> None:
    print(f"\n=== Evaluation: {label} ===")
    header = (
        f"{'Domain':<8} {'wFmax':>8} {'Thresh':>8} {'Prec':>8} "
        f"{'Recall':>8} {'Smin':>8} {'AUROC':>8} {'AUPR':>8} {'Pred/Gold':>11}"
    )
    print(header)
    print("-" * len(header))
    for ns, m in metrics_by_ns.items():
        if m["n_pred"] == 0:
            continue
        ratio = f"{m['n_pred']}/{m['n_gold']}"
        print(
            f"{ns.upper():<8} {m['wfmax']:>8.4f} {m['threshold']:>8.4f} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['smin']:>8.4f} "
            f"{m['auc']:>8.4f} {m['aupr']:>8.4f} {ratio:>11}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate GO predictions with CAFA weighted Fmax, Smin, AUROC, and AUPR",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("config", type=str, help="Benchmark config file (e.g., evaluate/config/test_sp.cfg)")
    parser.add_argument(
        "--results",
        nargs="+",
        default=None,
        help="Prediction TSV file(s) to evaluate (overrides [evaluation] results in config)",
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        default=["mf", "bp", "cc"],
        choices=["mf", "bp", "cc"],
        help="Domains to evaluate",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional directory to write thresholded per-pair predictions",
    )
    args = parser.parse_args()

    cfg_path = args.config
    if not os.path.exists(cfg_path):
        print(f"Error: config file not found: {cfg_path}", file=sys.stderr)
        sys.exit(1)

    cfg_dir = os.path.dirname(os.path.abspath(cfg_path))
    conf = configparser.ConfigParser()
    conf.read(cfg_path)

    obo_path = _resolve_path(conf.get("annotations", "ontology"), cfg_dir)
    ontology = GeneOntology(obo_path)

    pro_anno = {
        ns: Annotation.load(_resolve_path(conf.get("annotations", ns), cfg_dir), ontology)
        for ns in NS_ID
    }
    type_list = {
        ns: get_type_list(_resolve_path(conf.get("type_file", ns, fallback=None), cfg_dir))
        for ns in NS_ID
    }
    label_list = get_label_list(
        _resolve_path(conf.get("label", "label_list"), cfg_dir), ontology
    )

    ic = None
    if conf.has_option("annotations", "ic"):
        ic = {}
        ic_path = _resolve_path(conf.get("annotations", "ic"), cfg_dir)
        with open(ic_path, "r", encoding="utf-8") as fp:
            for line in fp:
                parts = line.strip().split()
                if len(parts) >= 2:
                    ic[parts[0]] = float(parts[1])

    result_files: List[str] = []
    if args.results:
        result_files = args.results
    elif conf.has_option("evaluation", "results") and conf.get("evaluation", "results").strip():
        result_files = [
            _resolve_path(p, cfg_dir)
            for p in conf.get("evaluation", "results").split()
        ]
    elif conf.has_option("output", "top-results") and conf.get("output", "top-results").strip():
        result_files = [_resolve_path(conf.get("output", "top-results"), cfg_dir)]
    else:
        print(
            "Error: no prediction files specified. Pass --results <file.txt> or set [evaluation] results in config.",
            file=sys.stderr,
        )
        sys.exit(1)

    out_dir = args.output_dir or conf.get("output", "dir", fallback=None)

    for res_file in result_files:
        if not os.path.exists(res_file):
            print(f"Error: prediction file not found: {res_file}", file=sys.stderr)
            continue

        term_scores = get_term_scores(res_file, ontology)
        metrics_by_ns = evaluate(
            term_scores, pro_anno, type_list, label_list, ic, domains=args.domains
        )
        print_summary(os.path.basename(res_file), metrics_by_ns)

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, os.path.basename(res_file))
            root_set = set(ROOT_TERMS)
            with open(out_path, "w", encoding="utf-8") as wf:
                thresh_str = "\t".join(
                    f"{ns}={metrics_by_ns[ns]['threshold']:.6f}" for ns in args.domains
                )
                print(f"# thresholds\t{thresh_str}", file=wf)
                for ns in args.domains:
                    cut = metrics_by_ns[ns]["threshold"]
                    valid_pids = set(type_list[ns])
                    for pid, gos in term_scores[ns].items():
                        if pid not in valid_pids:
                            continue
                        for go_term, score in gos.items():
                            if go_term in root_set:
                                continue
                            exceed = 1 if score >= cut else 0
                            annotated = pid in pro_anno[ns] and go_term in pro_anno[ns][pid]
                            correct = "T" if (exceed == 1 and annotated) or (exceed == 0 and not annotated) else "F"
                            print(ns, exceed, correct, pid, go_term, score, sep="\t", file=wf)
            print(f"Saved thresholded details to {out_path}")


if __name__ == "__main__":
    main()
