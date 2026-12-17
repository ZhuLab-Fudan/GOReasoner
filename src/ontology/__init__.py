"""Gene Ontology utilities package."""

from .utils import (
    Annotation,
    EvalAnnotation,
    GeneOntology,
    NS_ID,
    NS_ID_FC2S,
    get_label_list,
    get_protein_species,
    get_sample,
    get_term_scores,
    get_type_list,
)

__all__ = [
    "Annotation",
    "EvalAnnotation",
    "GeneOntology",
    "NS_ID",
    "NS_ID_FC2S",
    "get_label_list",
    "get_protein_species",
    "get_sample",
    "get_term_scores",
    "get_type_list",
]
