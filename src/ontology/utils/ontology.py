#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Gene Ontology DAG representation and true-path propagation."""

from collections import defaultdict, deque
from typing import Dict, Iterable, List, Set

from goatools.obo_parser import GODag

from .data_utils import NS_ID_FC2S, ROOT_TERMS

__all__ = ["GOTerm", "GeneOntology"]


class GOTerm:
    """Lightweight wrapper around a goatools GOTerm node."""

    def __init__(self, go_term):
        self.id = go_term.id
        self.parents: Set[str] = {p.id for p in go_term.parents}
        if hasattr(go_term, "relationship"):
            for parent in go_term.relationship.get("part_of", set()):
                if parent.namespace == go_term.namespace:
                    self.parents.add(parent.id)
        self.name = go_term.name
        self.namespace = self.ns = NS_ID_FC2S[go_term.namespace]
        self.children: Set[str] = set()
        self.depth = 0


class GeneOntology(dict):
    """Gene Ontology DAG loaded from a go-basic.obo file."""

    def __init__(self, obo_file_path: str):
        super().__init__()
        go_dag = GODag(obo_file_path, "relationship")
        for go_id, go_term in go_dag.items():
            self[go_id] = GOTerm(go_term)
        self.root_term = list(ROOT_TERMS)
        self.get_children()
        self.get_depth()

    def transfer(self, go_list: Iterable[str]) -> Set[str]:
        """Return all terms in go_list together with all their ancestors."""
        valid = [x for x in go_list if x in self]
        ancestors, current = set(valid), set(valid)
        while current:
            nxt = set()
            for go_term in current:
                if go_term in self:
                    nxt |= self[go_term].parents - ancestors
            current = nxt
            ancestors |= current
        return ancestors

    def get_children(self) -> None:
        for go_id in self:
            for parent in self[go_id].parents:
                if parent in self:
                    self[parent].children.add(go_id)

    def get_depth(self) -> None:
        for term in self:
            self[term].depth = 0
        for root in self.root_term:
            if root in self:
                self[root].depth = 1

        queue = deque(r for r in self.root_term if r in self)
        while queue:
            current = queue.popleft()
            next_depth = self[current].depth + 1
            for child in self[current].children:
                if next_depth > self[child].depth:
                    self[child].depth = next_depth
                    queue.append(child)

    def get_sibling_terms(self, go_id: str) -> Set[str]:
        if go_id not in self:
            return set()
        siblings: Set[str] = set()
        for parent_id in self[go_id].parents:
            siblings.update(self[parent_id].children)
        siblings.discard(go_id)
        return siblings

    def generate_negative_samples(self, input_dict: Dict[str, List[str]]) -> Dict[str, Set[str]]:
        negative_samples = defaultdict(set)
        for protein, go_terms in input_dict.items():
            for go_id in go_terms:
                siblings = self.get_sibling_terms(go_id)
                siblings.difference_update(go_terms)
                negative_samples[protein].update(siblings)
        return negative_samples

    def transfer_scores(self, term_scores: Dict[str, float]) -> Dict[str, float]:
        """Propagate non-negative scores upward via max aggregation."""
        scores: Dict[str, float] = defaultdict(float)
        for go_term in sorted(self.transfer(term_scores.keys()), key=lambda x: self[x].depth, reverse=True):
            scores[go_term] = max(scores[go_term], term_scores.get(go_term, 0.0))
            for parent_id in self[go_term].parents:
                scores[parent_id] = max(scores[parent_id], scores[go_term])
        return dict(scores)

    def transfer_scores_with_negatives(self, term_scores: Dict[str, float]) -> Dict[str, float]:
        """Propagate signed scores (including negatives) upward via max aggregation."""
        scores: Dict[str, float] = {}
        neg_inf = float("-inf")
        for go_term in term_scores:
            if go_term not in self:
                continue
            for parent_id in self[go_term].parents:
                scores[parent_id] = max(
                    scores.get(parent_id, neg_inf),
                    term_scores.get(parent_id, neg_inf),
                    term_scores.get(go_term, neg_inf),
                )

        for go_term in sorted(self.transfer(term_scores.keys()), key=lambda x: self[x].depth, reverse=True):
            if go_term not in scores:
                scores[go_term] = term_scores.get(go_term, neg_inf)
            else:
                scores[go_term] = max(scores[go_term], term_scores.get(go_term, neg_inf))
            for parent_id in self[go_term].parents:
                if parent_id not in scores:
                    scores[parent_id] = scores[go_term]
                else:
                    scores[parent_id] = max(
                        scores[parent_id],
                        scores[go_term],
                        term_scores.get(parent_id, neg_inf),
                        term_scores.get(go_term, neg_inf),
                    )
        return scores
