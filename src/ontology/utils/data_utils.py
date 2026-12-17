#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Data loading and annotation utility functions for Gene Ontology evaluation."""

import datetime
import os
from collections import defaultdict
from typing import Dict, Iterable, Optional, Set

NS_ID = ["mf", "bp", "cc"]
NS_ID_FC2S = {
    "molecular_function": "mf",
    "biological_process": "bp",
    "cellular_component": "cc",
    "F": "mf",
    "P": "bp",
    "C": "cc",
}
RESULT_KEY_WORDS = ("AUTHOR", "MODEL", "KEYWORDS", "ACCURACY", "END")
ROOT_TERMS = ("GO:0008150", "GO:0003674", "GO:0005575")

__all__ = [
    "Annotation",
    "EvalAnnotation",
    "NS_ID",
    "NS_ID_FC2S",
    "RESULT_KEY_WORDS",
    "ROOT_TERMS",
    "get_blast_identity",
    "get_data",
    "get_now",
    "get_pmid_consensus_score",
    "get_protein_species",
    "get_term_scores",
    "get_type_list",
    "log",
    "output_res",
    "parse_fasta",
    "split_annotations_by_namespace",
    "write_fasta",
]


class Annotation(defaultdict):
    """Protein-to-GO annotation container with true-path propagation."""

    root = ROOT_TERMS

    def __init__(self):
        super().__init__(set)

    def combine(self, *args):
        for pro_anno in args:
            for name in pro_anno:
                self[name] = self[name] | pro_anno[name]
        return self

    @staticmethod
    def load(anno_files=None, ontology=None):
        if anno_files is None:
            return None
        if isinstance(anno_files, str):
            anno_files = [anno_files]
        pro_anno = Annotation()
        for funcs_file in anno_files:
            with open(funcs_file, "r", encoding="utf-8") as fp:
                for line in fp:
                    parts = line.split()
                    if len(parts) >= 2:
                        pid, go_term = parts[0], parts[1]
                        pro_anno[pid].add(go_term)
        if ontology is not None:
            root_set = set(Annotation.root)
            for pid in pro_anno:
                pro_anno[pid] = ontology.transfer(pro_anno[pid]) - root_set
        else:
            print("Warning: ontology is None; skipping true-path propagation.")
        return pro_anno


class EvalAnnotation(Annotation):
    """Alias of Annotation for evaluation datasets."""
    pass


def get_term_scores(res_file: Optional[str], ontology) -> Optional[Dict]:
    if res_file is None:
        return None
    term_scores = defaultdict(dict)
    for ns in NS_ID:
        term_scores[ns] = defaultdict(dict)
    with open(res_file, "r", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith(RESULT_KEY_WORDS) or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            pid, go_term, score = parts[0], parts[1], parts[2]
            if go_term in ontology:
                val = float(score)
                term_scores[ontology[go_term].ns][pid][go_term] = val
                term_scores[pid][go_term] = val
    return term_scores


def parse_fasta(fasta_file: str):
    from Bio import SeqIO
    return SeqIO.parse(fasta_file, "fasta")


def write_fasta(seqs, fasta_file: str):
    from Bio import SeqIO
    SeqIO.write(seqs, fasta_file, "fasta")


def get_data(train_seq_file: str, train_anno_file=None, ontology=None):
    return list(parse_fasta(train_seq_file)), Annotation.load(train_anno_file, ontology)


def output_res(res_file: Optional[str], ontology, pred, top_k: int = 200):
    if res_file is None:
        return
    with open(res_file, "w", encoding="utf-8") as fp:
        for seq in pred:
            for func, score in sorted(pred[seq].items(), key=lambda x: x[1], reverse=True)[:top_k]:
                print(
                    seq,
                    func,
                    round(score, 3),
                    ontology[func].namespace,
                    ontology[func].name,
                    sep="\t",
                    file=fp,
                )


def split_annotations_by_namespace(data_file: str, bp_file: str, cc_file: str, mf_file: str):
    annotations = {}
    with open(data_file, "r", encoding="utf-8") as fp:
        for line in fp:
            pid, acc, ns = line.strip().split()[:3]
            if pid not in annotations:
                annotations[pid] = {"bp": set(), "cc": set(), "mf": set()}
            annotations[pid][ns].add(acc)
    with open(bp_file, "w", encoding="utf-8") as fbp,          open(cc_file, "w", encoding="utf-8") as fcc,          open(mf_file, "w", encoding="utf-8") as fmf:
        fps = {"bp": fbp, "cc": fcc, "mf": fmf}
        for pid, ns_map in annotations.items():
            for ns, terms in ns_map.items():
                if terms == {"GO:0005515"}:
                    continue
                for acc in terms:
                    print(pid, acc, file=fps[ns])


def get_protein_species(protein_species_file: str) -> Dict[str, str]:
    protein_species = {}
    with open(protein_species_file, "r", encoding="utf-8") as fp:
        for line in fp:
            parts = line.split()
            if len(parts) >= 2:
                protein_species[parts[0]] = parts[1]
    return protein_species


def get_type_list(type_file: Optional[str]) -> Optional[Set[str]]:
    if type_file is None:
        return None
    type_list = set()
    with open(type_file, "r", encoding="utf-8") as fp:
        for line in fp:
            val = line.strip()
            if val:
                type_list.add(val)
    return type_list


def get_blast_identity(file_path: Optional[str], binary: Optional[float] = None):
    if file_path is None:
        return None
    blast_id = {}
    with open(file_path, "r", encoding="utf-8") as fp:
        for line in fp:
            pid, score = line.split()[:2]
            blast_id[pid] = float(score) if binary is None else int(float(score) >= binary)
    return blast_id


def get_pmid_term_score(res_file: str):
    term_scores = defaultdict(dict)
    with open(res_file, "r", encoding="utf-8") as fp:
        for line in fp:
            if line.startswith(RESULT_KEY_WORDS):
                continue
            pid, pmid, go_term, score = line.split()[:4]
            term_scores[(pid, pmid)][go_term] = float(score)
    return term_scores


def get_pmid_consensus_score(res_file: str, alpha: float = 1.0):
    term_scores = get_pmid_term_score(res_file)
    res = defaultdict(lambda: defaultdict(lambda: 1.0))
    for (seq, _pmid), scores in term_scores.items():
        for go_term, score in scores.items():
            res[seq][go_term] *= 1.0 - alpha * score
    for seq in res:
        for go_term in res[seq]:
            res[seq][go_term] = 1.0 - res[seq][go_term]
    return res


def get_now() -> str:
    return datetime.datetime.now().strftime("%y-%m-%d %H:%M:%S")


def log(*args):
    print(f"[{datetime.datetime.now()}]", *args)
