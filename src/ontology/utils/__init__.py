#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gene Ontology parsing, annotation loading, and evaluation helpers."""

import joblib
import numpy as np

from .data_utils import (
    Annotation,
    EvalAnnotation,
    NS_ID,
    NS_ID_FC2S,
    ROOT_TERMS,
    get_blast_identity,
    get_data,
    get_now,
    get_pmid_consensus_score,
    get_protein_species,
    get_term_scores,
    get_type_list,
    log,
    output_res,
    parse_fasta,
    split_annotations_by_namespace,
    write_fasta,
)
from .ontology import GeneOntology, GOTerm
from .label_list import get_label_list
from .sample import get_sample


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def save(save_path, content, key="model"):
    joblib.dump(content, save_path)


def load(load_path, key="model"):
    return joblib.load(load_path)


__all__ = [
    "Annotation",
    "EvalAnnotation",
    "GOTerm",
    "GeneOntology",
    "NS_ID",
    "NS_ID_FC2S",
    "ROOT_TERMS",
    "get_blast_identity",
    "get_data",
    "get_label_list",
    "get_now",
    "get_pmid_consensus_score",
    "get_protein_species",
    "get_sample",
    "get_term_scores",
    "get_type_list",
    "load",
    "log",
    "output_res",
    "parse_fasta",
    "save",
    "sigmoid",
    "split_annotations_by_namespace",
    "write_fasta",
]
