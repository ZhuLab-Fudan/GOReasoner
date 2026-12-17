#!/usr/bin/env python3
"""Interactive single-term (or single-protein multi-term) GO verification CLI.

Evaluates whether provided literature text or PubMed articles support one or
more candidate GO terms for a given protein using GOExplainer.
"""

import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional


def fetch_pubmed_articles(pmids: List[str], email: Optional[str] = None) -> Dict[str, str]:
    """Fetch titles and abstracts from NCBI PubMed via Biopython Entrez."""
    from Bio import Entrez

    Entrez.email = email or os.environ.get("NCBI_EMAIL", "goreasoner-user@example.com")
    articles: Dict[str, str] = {}

    for raw_pmid in pmids:
        pmid = raw_pmid.strip()
        if not pmid:
            continue
        try:
            handle = Entrez.efetch(db="pubmed", id=pmid, rettype="xml", retmode="xml")
            xml_data = handle.read()
            handle.close()

            root = ET.fromstring(xml_data)
            title_el = root.find(".//ArticleTitle")
            title = "".join(title_el.itertext()) if title_el is not None else ""

            abstract_parts = [
                "".join(el.itertext()) for el in root.findall(".//AbstractText")
            ]
            abstract = " ".join(part.strip() for part in abstract_parts if part.strip())
            full_text = f"{title}. {abstract}".strip()
            if full_text:
                articles[pmid] = full_text
        except Exception as exc:
            print(f"Warning: failed to fetch PMID {pmid}: {exc}", file=sys.stderr)

    return articles


def parse_structured_response(raw_answer: str) -> Dict[str, str]:
    """Split GOExplainer TSV output into evidence and reasoning fields."""
    parts = raw_answer.split("\t")
    evidence = parts[2].strip() if len(parts) >= 3 else ""
    reasoning = parts[3].strip() if len(parts) >= 4 else raw_answer
    return {"evidence": evidence, "reasoning": reasoning}


def print_result(result: Dict) -> None:
    print("\n" + "=" * 68)
    print("GOReasoner Single-Term Verification")
    print("=" * 68)
    print(f"Protein           : {result['protein_name']}")
    print(f"GO Term           : {result['goid']} ({result['domain'].upper()})")
    print(f"GO Definition     : {result['go_definition']}")
    print(f"Verdict           : {result['verdict']}")
    print(f"JRJ Score ([-1,1]): {result['signed_jrj_score']:+.4f}")
    print(f"JRJ Prob  ([0,1]) : {result['normalized_jrj_score']:.4f}")
    if result.get("pmids"):
        pmid_str = ", ".join(result["pmids"])
        print(f"PMIDs             : {pmid_str}")
    print(f"Evidence          : {result['evidence']}")
    print(f"Reasoning         : {result['reasoning']}")
    print("=" * 68 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify one or more candidate GO terms for a protein from literature",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="whitneyyan0122/GOExplainer-Qwen3-8B",
        help="Hugging Face model ID or local path to GOExplainer checkpoint",
    )
    parser.add_argument("--lora_path", type=str, default=None, help="Optional LoRA adapter path")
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
        help="Optional UniProt ID -> protein name dictionary (.npy)",
    )
    parser.add_argument("--gpu", type=str, default=None, help="Optional CUDA_VISIBLE_DEVICES")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--jrj_gamma", type=float, default=0.7)
    parser.add_argument("--jrj_min_k_ratio", type=float, default=0.4)

    parser.add_argument("--protein_name", type=str, required=True, help="Protein name or UniProt ID")
    parser.add_argument("--goid", type=str, default=None, help="Single candidate GO ID (e.g., GO:0005524)")
    parser.add_argument("--goids_file", type=str, default=None, help="File with one GO ID per line")
    parser.add_argument("--domain", type=str, required=True, choices=["mf", "bp", "cc"])

    parser.add_argument("--literature", type=str, default=None, help="Direct literature statement text")
    parser.add_argument("--literature_file", type=str, default=None, help="Text file containing literature")
    parser.add_argument("--pmids", type=str, default=None, help="Comma-separated PubMed IDs to fetch")
    parser.add_argument("--email", type=str, default=None, help="Email for NCBI Entrez (used with --pmids)")

    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    if not any([args.literature, args.literature_file, args.pmids]):
        parser.error("Provide one of --literature, --literature_file, or --pmids.")
    if not args.goid and not args.goids_file:
        parser.error("Provide either --goid or --goids_file.")

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import numpy as np

    repo_root = os.path.dirname(os.path.abspath(__file__))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from src.GOExplainer import GOExplainer

    go_definitions: Dict[str, str] = np.load(args.go_definitions, allow_pickle=True).item()
    proid2name: Dict[str, str] = {}
    if args.proid2name and os.path.exists(args.proid2name):
        proid2name = np.load(args.proid2name, allow_pickle=True).item()

    pmids: Optional[List[str]] = None
    if args.literature:
        literature = args.literature
    elif args.literature_file:
        with open(args.literature_file, "r", encoding="utf-8") as f:
            literature = f.read()
    else:
        pmids = [p.strip() for p in args.pmids.split(",") if p.strip()]
        articles = fetch_pubmed_articles(pmids, email=args.email)
        if not articles:
            print("Error: could not retrieve text for any supplied PMID.", file=sys.stderr)
            sys.exit(1)
        literature = " ".join(articles.values())

    if args.goids_file:
        with open(args.goids_file, "r", encoding="utf-8") as f:
            goids = [line.strip() for line in f if line.strip()]
    else:
        goids = [args.goid]

    valid_goids = [g for g in goids if g in go_definitions]
    missing = [g for g in goids if g not in go_definitions]
    if missing:
        print(f"Warning: skipping GO IDs missing from definitions: {missing}", file=sys.stderr)
    if not valid_goids:
        print("Error: no valid GO IDs found.", file=sys.stderr)
        sys.exit(1)

    explainer = GOExplainer(
        model_path=args.model_path,
        lora_path=args.lora_path,
        proid2name=proid2name,
        gpu_memory_utilization=args.gpu_memory_utilization,
        jrj_gamma=args.jrj_gamma,
        jrj_min_k_ratio=args.jrj_min_k_ratio,
    )

    resolved_name = proid2name.get(args.protein_name, args.protein_name)
    score_dict, reason_dict = explainer.get_score(
        protein_id=args.protein_name,
        statement=literature,
        domain=args.domain,
        go_list=valid_goids,
        go_definitions=go_definitions,
        protein_name=resolved_name,
    )

    results = []
    for goid in valid_goids:
        signed_score = float(score_dict[goid])
        raw_answer = reason_dict[goid]
        parsed = parse_structured_response(raw_answer)
        record = {
            "protein_name": resolved_name,
            "goid": goid,
            "go_definition": go_definitions[goid],
            "domain": args.domain,
            "verdict": "True" if signed_score > 0 else "False",
            "signed_jrj_score": signed_score,
            "normalized_jrj_score": (signed_score + 1.0) * 0.5,
            "evidence": parsed["evidence"],
            "reasoning": parsed["reasoning"],
            "raw_output": raw_answer,
            "pmids": pmids,
        }
        results.append(record)
        print_result(record)

    if args.output:
        out_dir = os.path.dirname(os.path.abspath(args.output))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        payload = results[0] if len(results) == 1 and not args.goids_file else results
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Saved result to {args.output}")


if __name__ == "__main__":
    main()
