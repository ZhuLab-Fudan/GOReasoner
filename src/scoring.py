"""Judgement-Reason Joint (JRJ) confidence scoring for GOExplainer.

Combines the judgement token probability (P_j) with the geometric mean of the
least probable k% tokens in the biological reasoning segment (P_r):

    unsigned_jrj = (P_j ** gamma) * (P_r ** (1 - gamma))

with default gamma = 0.7 and min_k_ratio = 0.4 (bottom 40% tokens in reason).
GOExplainer applies the binary verdict sign (+1 for True, -1 for False) to obtain
signed JRJ scores in [-1, 1], which consensus fusion maps to [0, 1] via (s + 1) / 2.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


NOISE_CHARS = {'"', "'", "\u201c", "\u201d", "<|im_end|>", ".", ",", " "}


def calculate_jrj_confidence(
    tokens: Sequence[str],
    log_token_probs: Sequence[float],
    min_k_ratio: float = 0.4,
    alpha: float = 0.7,
    exclude_punct: bool = True,
) -> float:
    """Compute unsigned JRJ confidence in [0, 1] from generated tokens and logprobs.

    Output format expected by semantic segmentation:
        [0: GOID] <TAB> [1: Judgement (True/False)] <TAB> [2: Evidence] <TAB> [3: Reason]
    """
    n = min(len(tokens), len(log_token_probs))
    if n == 0:
        return 0.0

    probs = [math.exp(lp) for lp in log_token_probs[:n]]

    sections: List[List[float]] = [[] for _ in range(4)]
    current_sec = 0

    for i in range(n):
        token = tokens[i]
        if "\t" in token:
            if current_sec < 3:
                current_sec += 1
            continue

        clean_tok = token.strip()
        if exclude_punct and (not clean_tok or clean_tok in NOISE_CHARS):
            continue

        sections[current_sec].append(probs[i])

    p_j = min(sections[1]) if sections[1] else 1e-5

    reason_probs = sections[3]
    if not reason_probs:
        p_r = 1e-5
    else:
        sorted_probs = sorted(reason_probs)
        num_k = min(len(sorted_probs), max(1, int(len(sorted_probs) * min_k_ratio)))
        mink_tokens = sorted_probs[:num_k]
        log_mink_sum = sum(math.log(max(p, 1e-10)) for p in mink_tokens)
        p_r = math.exp(log_mink_sum / num_k)

    return float((p_j ** alpha) * (p_r ** (1.0 - alpha)))


class GOConfidenceScorer:
    """Batch vLLM runner and JRJ confidence scorer for GOExplainer."""

    def __init__(
        self,
        jrj_gamma: float = 0.7,
        jrj_min_k_ratio: float = 0.4,
        exclude_punct: bool = True,
    ):
        self.jrj_gamma = jrj_gamma
        self.jrj_min_k_ratio = jrj_min_k_ratio
        self.exclude_punct = exclude_punct

    def calculate_confidence(
        self,
        tokens: Sequence[str],
        log_token_probs: Sequence[float],
    ) -> float:
        return calculate_jrj_confidence(
            tokens=tokens,
            log_token_probs=log_token_probs,
            min_k_ratio=self.jrj_min_k_ratio,
            alpha=self.jrj_gamma,
            exclude_punct=self.exclude_punct,
        )

    def _calculate_segmented_confidence(
        self,
        tokens: Sequence[str],
        log_token_probs: Sequence[float],
    ) -> float:
        return self.calculate_confidence(tokens=tokens, log_token_probs=log_token_probs)

    def get_generation_segment_confidence_batch(
        self,
        llm: Any,
        tokenizer: Any,
        batch_messages: List[List[Dict[str, str]]],
        sampling_params: Any,
        lora_request: Optional[Any] = None,
    ) -> List[Tuple[str, float, List[float], List[int], List[str]]]:
        """Run batch generation with vLLM and extract JRJ confidence scores.

        Always sets ``enable_thinking=False`` in ``apply_chat_template`` to match
        the Qwen3-8B non-thinking training setup of GOExplainer.
        """
        if not batch_messages:
            return []

        if getattr(sampling_params, "logprobs", None) is None or sampling_params.logprobs < 1:
            sampling_params.logprobs = 1

        prompts = [
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for messages in batch_messages
        ]

        request_outputs = llm.generate(
            prompts,
            sampling_params=sampling_params,
            lora_request=lora_request,
            use_tqdm=False,
        )

        results: List[Tuple[str, float, List[float], List[int], List[str]]] = []
        for req_out in request_outputs:
            seq_out = req_out.outputs[0]
            generated_text = seq_out.text
            token_ids = list(seq_out.token_ids)
            logprobs_list = seq_out.logprobs

            raw_logprobs: List[float] = []
            if logprobs_list:
                for tid, step_lp in zip(token_ids, logprobs_list):
                    if step_lp and tid in step_lp:
                        raw_logprobs.append(float(step_lp[tid].logprob))
                    else:
                        raw_logprobs.append(-10.0)

            decoded_tokens = [
                tokenizer.decode(tid, skip_special_tokens=True) for tid in token_ids
            ]

            unsigned_score = self.calculate_confidence(
                tokens=decoded_tokens,
                log_token_probs=raw_logprobs,
            )

            results.append(
                (generated_text, unsigned_score, raw_logprobs, token_ids, decoded_tokens)
            )

        return results
