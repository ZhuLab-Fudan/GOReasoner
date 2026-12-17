"""Ontology-Aware Dynamic Propagation-based Prediction (DPP).

Implements the bottom-up dynamic propagation algorithm over the candidate GO DAG:
1. Identify unresolved leaf nodes and evaluate them with GOExplainer.
2. Propagate positive scores upward to ancestors via max aggregation; prune
   negative leaves without upward propagation.
3. Repeat leaf selection over remaining unresolved nodes.
4. Re-query low-confidence propagated nodes whose score falls below the mean
   positive score.
"""

from typing import Dict, List, Optional, Tuple


ROOT_TERMS = ("GO:0008150", "GO:0003674", "GO:0005575")


class GOPropagator:
    """Ontology-aware dynamic propagation over the Gene Ontology DAG."""

    def __init__(
        self,
        ontology,
        root_terms: Tuple[str, ...] = ROOT_TERMS,
    ):
        self.ontology = ontology
        self.root_terms = set(root_terms)

    def find_leaf_nodes(self, terms: List[str]) -> List[str]:
        """Return leaf nodes within the induced subgraph of ``terms``."""
        term_set = set(terms)
        leaf_nodes: List[str] = []

        for term in terms:
            if term not in self.ontology:
                continue
            children = self.ontology[term].children
            if not children or not any(child in term_set for child in children):
                leaf_nodes.append(term)

        return leaf_nodes

    def transfer_scores(self, scores: Dict[str, float]) -> Dict[str, float]:
        """Propagate scores upward to ancestors and exclude the three GO roots."""
        if not scores:
            return {}
        propagated = self.ontology.transfer_scores_with_negatives(scores)
        for root in self.root_terms:
            propagated.pop(root, None)
        return propagated

    def propagate_scores(
        self,
        protein_id: str,
        statement: str,
        domain: str,
        go_term_list: List[str],
        scorer,
        go_definitions: Dict[str, str],
        batch_size: int = 32,
        protein_name: Optional[str] = None,
    ) -> Tuple[Dict[str, float], Dict[str, str], Tuple[int, int]]:
        """Run ontology-aware Dynamic Propagation-based Prediction (DPP).

        Returns:
            score_dict: Mapping goid -> signed JRJ score in [-1, 1].
            reason_dict: Mapping goid -> evidence/reasoning string (direct or transferred).
            call_stats: Tuple of (total_valid_candidates, direct_llm_calls).
        """
        score_dict: Dict[str, float] = {}
        reason_dict: Dict[str, str] = {}
        score_to_goid: Dict[float, str] = {}
        calculated_terms = set()

        # Deduplicate while preserving order, keeping terms present in both ontology and definitions
        seen = set()
        remaining_terms: List[str] = []
        for goid in go_term_list:
            if goid not in seen and goid in self.ontology and go_definitions.get(goid):
                seen.add(goid)
                remaining_terms.append(goid)

        total_candidates = len(remaining_terms)
        if total_candidates == 0:
            return {}, {}, (0, 0)

        # Steps 1-3: Bottom-up leaf scoring and positive upward propagation
        while remaining_terms:
            leaves = self.find_leaf_nodes(remaining_terms)
            if not leaves:
                break

            scores_to_propagate: Dict[str, float] = {}
            leaf_scores, leaf_reasons = scorer.get_score(
                protein_id=protein_id,
                statement=statement,
                domain=domain,
                go_list=leaves,
                go_definitions=go_definitions,
                batch_size=batch_size,
                protein_name=protein_name,
            )

            for leaf in leaves:
                if leaf not in leaf_scores:
                    calculated_terms.add(leaf)
                    continue
                score = leaf_scores[leaf]
                if score > 0:
                    scores_to_propagate[leaf] = score
                calculated_terms.add(leaf)
                score_dict[leaf] = score
                reason_dict[leaf] = leaf_reasons[leaf]
                score_to_goid[score] = leaf

            propagated: Dict[str, float] = {}
            if scores_to_propagate:
                propagated = self.transfer_scores(scores_to_propagate)
                for term, prop_score in propagated.items():
                    if term not in score_dict:
                        score_dict[term] = prop_score
                    else:
                        score_dict[term] = max(score_dict[term], prop_score)

                    best_score = score_dict[term]
                    if best_score == float("-inf"):
                        reason_dict[term] = f"{term}\tFalse\tError"
                    elif best_score in score_to_goid:
                        source_goid = score_to_goid[best_score]
                        if source_goid != term:
                            reference = reason_dict.get(source_goid, "")
                            reason_body = " ".join(reference.split()[2:])
                            judgement = best_score > 0
                            reason_dict[term] = (
                                f"{term}\t{judgement}\t"
                                f"[Transfer from {source_goid}] {reason_body}"
                            )

            resolved = set(propagated.keys()) | calculated_terms
            remaining_terms = [t for t in remaining_terms if t not in resolved]

        # Step 4: Selective refinement of low-confidence propagated nodes
        if score_dict:
            positive_scores = [s for s in score_dict.values() if s > 0]
            if positive_scores:
                threshold = sum(positive_scores) / len(positive_scores)
            else:
                threshold = sum(score_dict.values()) / len(score_dict)

            terms_to_recalculate = [
                term
                for term, score in score_dict.items()
                if term not in calculated_terms
                and score < threshold
                and go_definitions.get(term)
            ]

            if terms_to_recalculate:
                recalc_scores, recalc_reasons = scorer.get_score(
                    protein_id=protein_id,
                    statement=statement,
                    domain=domain,
                    go_list=terms_to_recalculate,
                    go_definitions=go_definitions,
                    batch_size=batch_size,
                    protein_name=protein_name,
                )
                for term in terms_to_recalculate:
                    if term not in recalc_scores:
                        continue
                    new_score = recalc_scores[term]
                    score_dict[term] = new_score
                    reason_dict[term] = recalc_reasons[term]
                    calculated_terms.add(term)
                    score_to_goid[new_score] = term

        return score_dict, reason_dict, (total_candidates, len(calculated_terms))
