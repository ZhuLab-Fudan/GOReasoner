"""Prompt template for GOExplainer evidence-grounded verification.

This module defines the exact system, instruction, and input prompt templates
used to train and evaluate GOExplainer (W-DPO Qwen3-8B).
"""

from typing import Dict, List


class PromptTemplate:
    """Manages prompt templates for GOExplainer."""

    SYSTEM_PROMPT = (
        "You are a biomedical expert and Gene Ontology (GO) curator trained in "
        "UniProt-GOA standards. You integrate text-based evidence from literature "
        "with biological inference, including known protein family properties, "
        "secretion pathways, viral replication mechanisms, and subcellular "
        "localization rules. Always extract literal evidence from the statement "
        "first. Only add brief biological inference when necessary to justify the "
        "decision. If neither textual evidence nor biological reasoning supports a "
        "GO term, mark it as False."
    )

    INSTRUCTION = (
        "## Task\n"
        "Given:\n"
        "1. **Protein name**\n"
        "2. **GO domain**: one of {Biological Process (BP), Molecular Function (MF), Cellular Component (CC)}\n"
        "3. **Statement**: a functional or localization statement extracted from scientific literature\n"
        "4. **Candidate**: GO ID with definitions\n\n"
        "Your goal:\n"
        "For candidate GO ID:\n"
        "- Step 1: Extract **exact sentences or phrases** from the statement that describe the function or localization of the **given protein**. Quote the original text exactly; do not paraphrase.\n"
        "- Step 2: Add short inferred reasoning to justify your decision.\n"
        "- Step 3: Based on the combined textual and biological evidence, decide whether the GO term is relevant to the given protein.\n\n"
        "## Output format:\n"
        "One line in the format:\n"
        "GOID\tTrue/False\t\"exact evidence from statement\"\tshort reasoning\n"
        "Do not summarize or paraphrase the evidence. Do not include extra formatting or commentary."
    )

    INPUT_TEMPLATE = (
        "### Input:\n"
        "\"protein\": {protein_name}\n"
        "\"domain\": {go_domain}\n"
        "\"statement\": {statement_text}\n"
        "\"candidate\": {candidates} "
    )

    def __init__(self):
        self.system_prompt = self.SYSTEM_PROMPT
        self.instruction = self.INSTRUCTION
        self.input_template = self.INPUT_TEMPLATE

    def format_input(
        self,
        protein_name: str,
        go_domain: str,
        statement_text: str,
        candidates: str,
    ) -> str:
        """Format the user input block."""
        return self.input_template.format(
            protein_name=protein_name,
            go_domain=go_domain,
            statement_text=statement_text,
            candidates=candidates,
        )

    def create_messages(self, formatted_input: str) -> List[Dict[str, str]]:
        """Create OpenAI/Qwen chat-format messages."""
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": self.instruction + formatted_input},
        ]
