#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Label list loading utility for GO evaluation."""

from collections import defaultdict
from typing import Dict, List, Optional

__all__ = ["get_label_list"]


def get_label_list(term_file: Optional[str], ontology) -> Optional[Dict[str, List[str]]]:
    if term_file is None:
        return None
    label_list: Dict[str, List[str]] = defaultdict(list)
    root_set = set(ontology.root_term)
    with open(term_file, "r", encoding="utf-8") as fp:
        for line in fp:
            go_term = line.strip()
            if go_term in ontology and go_term not in root_set:
                label_list[ontology[go_term].ns].append(go_term)
    return label_list
