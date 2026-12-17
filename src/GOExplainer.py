"""GOExplainer: LLM-based evidence-grounded GO term verifier.

Wraps vLLM inference, prefix-preserving token-budget truncation (7,680 tokens),
protein name lookup, JRJ confidence scoring, and disk caching.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from .prompt_template import PromptTemplate
from .scoring import GOConfidenceScorer


class GOExplainer:
    """Evidence-grounded GO verification model powered by vLLM."""

    def __init__(
        self,
        model_path: str = "whitneyyan0122/GOExplainer-Qwen3-8B",
        lora_path: Optional[str] = None,
        proid2name: Optional[Dict[str, str]] = None,
        max_model_len: int = 8192,
        max_prefix_len: int = 7680,
        gpu_memory_utilization: float = 0.85,
        temperature: float = 0.0,
        max_tokens: int = 256,
        jrj_gamma: float = 0.7,
        jrj_min_k_ratio: float = 0.4,
        seed: int = 42,
    ):
        self.model_path = model_path
        self.lora_path = lora_path
        self.proid2name = proid2name or {}
        self.max_prefix_len = max_prefix_len

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        self.llm = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_lora=bool(lora_path),
            enable_prefix_caching=True,
        )

        self.sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_tokens,
            stop_token_ids=[self.tokenizer.eos_token_id],
            logprobs=1,
            seed=seed,
        )

        self.lora_request = (
            LoRARequest("gollm_adapter", 1, lora_path) if lora_path else None
        )

        self.scorer = GOConfidenceScorer(
            jrj_gamma=jrj_gamma,
            jrj_min_k_ratio=jrj_min_k_ratio,
        )
        self.prompt_template = PromptTemplate()

        # Cache: {protein_id: {goid: (raw_logprobs, None, token_ids)}}
        self.log_probs_cache: Dict[str, Dict[str, Tuple]] = {}

    def resolve_protein_name(self, protein_id: str) -> str:
        """Look up human-readable protein name, falling back to protein_id."""
        return self.proid2name.get(protein_id, protein_id)

    @staticmethod
    def _parse_answer(answer: str, goid: str) -> Tuple[bool, str]:
        """Parse structured GOExplainer output and extract the binary judgement."""
        try:
            tokens = answer.split()
            if len(tokens) < 4:
                if "True" in answer:
                    return True, f"{goid}\tTrue\t{answer}"
                if "False" in answer:
                    return False, f"{goid}\tFalse\t{answer}"
                return False, f"{goid}\tFalse\tParse Error: {answer}"

            judgement = tokens[1]
            if judgement == "True":
                return True, answer
            if judgement == "False":
                return False, answer

            if "True" in answer:
                return True, answer
            if "False" in answer:
                return False, answer
            return False, f"{goid}\tFalse\tParse Error: {answer}"
        except Exception as exc:
            return False, f"{goid}\tFalse\t{exc}: {answer}"

    def _truncate_statement(
        self,
        statement: str,
        protein_name: str,
        domain: str,
        max_prefix_len: Optional[int] = None,
    ) -> str:
        """Truncate literature statement at token level to fit the prefix budget."""
        budget = max_prefix_len if max_prefix_len is not None else self.max_prefix_len

        temp_input = self.prompt_template.format_input(
            protein_name=protein_name,
            go_domain=domain,
            statement_text="",
            candidates="",
        )
        temp_messages = self.prompt_template.create_messages(temp_input)
        prompt_base = self.tokenizer.apply_chat_template(
            temp_messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        len_base = len(self.tokenizer.encode(prompt_base))
        available_len = max(0, budget - len_base)

        statement_tokens = self.tokenizer.encode(statement)
        if len(statement_tokens) > available_len:
            truncated_tokens = statement_tokens[:available_len]
            return self.tokenizer.decode(truncated_tokens, skip_special_tokens=True)
        return statement

    def get_score(
        self,
        protein_id: str,
        statement: str,
        domain: str,
        go_list: List[str],
        go_definitions: Dict[str, str],
        batch_size: int = 32,
        protein_name: Optional[str] = None,
    ) -> Tuple[Dict[str, float], Dict[str, str]]:
        """Score a list of candidate GO terms for a single protein.

        Returns:
            score_dict: Mapping goid -> signed JRJ score in [-1, 1].
            reason_dict: Mapping goid -> structured response string.
        """
        score_dict: Dict[str, float] = {}
        reason_dict: Dict[str, str] = {}

        resolved_name = protein_name or self.resolve_protein_name(protein_id)
        truncated_statement = self._truncate_statement(
            statement=statement,
            protein_name=resolved_name,
            domain=domain,
        )

        for start in range(0, len(go_list), batch_size):
            batch = go_list[start : start + batch_size]
            batch_prompts: List[List[Dict[str, str]]] = []
            uncached_goids: List[str] = []

            for goid in batch:
                if self._is_cached(protein_id, goid):
                    cached_score, cached_reason = self._get_cached_result(
                        protein_id, goid
                    )
                    score_dict[goid] = cached_score
                    reason_dict[goid] = cached_reason
                    continue

                if goid not in go_definitions:
                    continue

                input_candidate = f"**{goid}**: {go_definitions[goid]}"
                formatted_input = self.prompt_template.format_input(
                    protein_name=resolved_name,
                    go_domain=domain,
                    statement_text=truncated_statement,
                    candidates=input_candidate,
                )
                messages = self.prompt_template.create_messages(formatted_input)
                batch_prompts.append(messages)
                uncached_goids.append(goid)

            if not batch_prompts:
                continue

            outputs = self.scorer.get_generation_segment_confidence_batch(
                llm=self.llm,
                tokenizer=self.tokenizer,
                batch_messages=batch_prompts,
                sampling_params=self.sampling_params,
                lora_request=self.lora_request,
            )

            for goid, output in zip(uncached_goids, outputs):
                answer, unsigned_score, raw_logprobs, token_ids, _decoded_tokens = output
                is_true, parsed_answer = self._parse_answer(answer, goid)
                signed_score = unsigned_score if is_true else -1.0 * unsigned_score

                score_dict[goid] = signed_score
                reason_dict[goid] = parsed_answer
                self._cache_result(protein_id, goid, raw_logprobs, token_ids)

        return score_dict, reason_dict

    def _is_cached(self, protein_id: str, goid: str) -> bool:
        if protein_id not in self.log_probs_cache:
            return False
        if goid not in self.log_probs_cache[protein_id]:
            return False
        cached_data = self.log_probs_cache[protein_id][goid]
        decoded = self.tokenizer.decode(cached_data[-1], skip_special_tokens=True)
        tokens = decoded.split()
        return len(tokens) > 2 and goid in tokens

    def _get_cached_result(self, protein_id: str, goid: str) -> Tuple[float, str]:
        cached_data = self.log_probs_cache[protein_id][goid]
        raw_logprobs = cached_data[0]
        token_ids = cached_data[-1]

        decoded_tokens = [
            self.tokenizer.decode(tid, skip_special_tokens=True) for tid in token_ids
        ]
        unsigned_score = self.scorer.calculate_confidence(
            tokens=decoded_tokens,
            log_token_probs=raw_logprobs,
        )

        answer = self.tokenizer.decode(token_ids, skip_special_tokens=True)
        is_true, parsed_answer = self._parse_answer(answer, goid)
        signed_score = unsigned_score if is_true else -1.0 * unsigned_score
        return signed_score, parsed_answer

    def _cache_result(
        self,
        protein_id: str,
        goid: str,
        raw_logprobs: List[float],
        token_ids: List[int],
    ) -> None:
        self.log_probs_cache.setdefault(protein_id, {})[goid] = (
            raw_logprobs,
            None,
            token_ids,
        )

    def save_cache(self, cache_path: str) -> None:
        parent = os.path.dirname(cache_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        np.save(cache_path, self.log_probs_cache)

    def load_cache(self, cache_path: str) -> None:
        if cache_path and os.path.exists(cache_path):
            self.log_probs_cache = np.load(cache_path, allow_pickle=True).item()
            print(f"Loaded log-probability cache from {cache_path} ({len(self.log_probs_cache)} proteins)")
