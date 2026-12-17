# GOReasoner: Evidence-Grounded Verification for Protein Function Annotation with LLMs

**GOReasoner** is an evidence-grounded reasoning and refinement framework for Automated Function Prediction (AFP) of proteins. Given candidate Gene Ontology (GO) annotations from an upstream sequence- or text-based predictor together with retrieved biomedical literature, GOReasoner verifies each protein–GO claim with **GOExplainer**, calibrates decision certainty via the **Judgement–Reason Joint (JRJ)** confidence score, enforces GO true-path consistency through **Ontology-Aware Dynamic Propagation (DPP)**, and harmonizes evidence-derived scores with upstream predictions via **Consensus Fusion**.

---

## Framework Overview

<p align="center">
  <img src="assets/workflow.png" alt="GOReasoner Framework Overview" width="100%" />
</p>

GOReasoner follows a three-stage **Initiate → Reason → Refine** workflow:

1. **Stage I — Initiate (Candidate Generation):** An upstream Automated Function Prediction (AFP) model (e.g., GORetriever, GOAnnotator, SVM-ESM2, or MLP+DS) generates candidate GO terms with initial scores $f_{\mathrm{init}}(x)$, while protein-linked biomedical literature is segmented into contextual chunks.
2. **Stage II — Reason (`GOReasoner.py`):** **GOExplainer** verifies each candidate `(protein, GO, literature)` claim in non-thinking mode, returning a binary verdict, verbatim evidence quote, biological reasoning, and a calibrated **Judgement–Reason Joint (JRJ)** confidence score ($\mathrm{signed\_jrj} = (\pm 1)\, P_j^{\gamma} P_r^{1-\gamma}$, $\gamma=0.7$, $k=40\%$). **Ontology-Aware Dynamic Propagation (DPP)** traverses the candidate GO DAG bottom-up to prune negative leaves, propagate positive support upward, and selectively refine weak positive nodes.
3. **Stage III — Refine (`consensus_fusion.py`):** Harmonizes upstream predictions with normalized JRJ scores $f_{\mathrm{exp}}(x) = (\mathrm{signed\_jrj} + 1)/2$ via $S(x) = 1 - (1 - f_{\mathrm{init}}(x))(1 - \alpha f_{\mathrm{exp}}(x))$ ($\alpha=1.0$ for text-initialized benchmarks; $\alpha=0.5$ with `--neutralize_no` for sparse-literature `TR2024`), followed by CAFA-style evaluation (`evaluate/evaluate.py`).

---

## Model & Database Versions

To ensure full reproducibility, GOReasoner uses the following fixed pretrained checkpoint and public database versions:

| Resource | Version / Identifier | Notes |
| :--- | :--- | :--- |
| **GOExplainer Checkpoint** | [`whitneyyan0122/GOExplainer-Qwen3-8B`](https://huggingface.co/whitneyyan0122/GOExplainer-Qwen3-8B) | SFT + Judgement-Weighted DPO (W-DPO) on `Qwen/Qwen3-8B` (`enable_thinking=False`) |
| **Gene Ontology** | `go-basic.obo` (`releases/2023-01-01`) | 46,739 terms (`is_a` and intra-namespace `part_of` relations) |
| **Training Annotation Cutoff** | UniProt-GOA / Swiss-Prot (`2023-12-04`) | Time-delayed split; evaluation benchmarks strictly post-date training |
| **Inference Decoding** | Greedy (`temperature=0.0`, `max_tokens=256`, `seed=42`) | Prefix budget: 7,680 tokens (`max_model_len=8192`) |

---

## Hardware Requirements & Installation

### Requirements
- **GPU**: NVIDIA GPU with **≥ 24 GB VRAM** (model weights take ~15.3 GB in `bfloat16`). Verified on RTX 4090 / RTX 4090 D (24 GB and 48 GB).
- **Software**: Linux, Python 3.10–3.11, CUDA 12.x.
- **Verified Environment**: `Python 3.11`, `PyTorch 2.7.1+cu126`, `vLLM 0.10.1.1`, `transformers>=4.51`, `goatools>=1.3.0`.

### Setup

```bash
git clone https://github.com/ZhuLab-Fudan/GOReasoner.git
cd GOReasoner

conda create -n goreasoner python=3.11 -y
conda activate goreasoner

pip install -r requirements.txt
```

> **Tip (Hugging Face download):** By default, scripts load `whitneyyan0122/GOExplainer-Qwen3-8B` directly from Hugging Face Hub. You can also download the model locally first and pass `--model_path /path/to/GOExplainer-Qwen3-8B`.

---

## Repository Structure

```text
GOReasoner/
├── GOReasoner.py                  # Stage 2: Batch verification, JRJ scoring, and DPP propagation
├── consensus_fusion.py            # Stage 3: Consensus fusion (single-file & directory modes)
├── single_term_predict.py         # Interactive single-term / single-protein verification CLI
├── get_testdata.py                # Utility to convert candidate TSV files into GOReasoner JSON
├── requirements.txt               # Minimal, verified Python dependencies
├── assets/
│   └── workflow.png               # Framework overview figure
├── src/
│   ├── GOExplainer.py             # vLLM wrapper, 7,680-token prefix budget, logprob caching
│   ├── prompt_template.py         # Exact UniProt-GOA evidence-verification prompt template
│   ├── scoring.py                 # Judgement-Reason Joint (JRJ) confidence scorer
│   ├── propagation.py             # Ontology-Aware Dynamic Propagation (DPP) algorithm
│   ├── data_processor.py          # 150-token / 20-overlap chunking & local BM25 ranking
│   └── ontology/
│       ├── go-basic.obo           # Gene Ontology OBO (releases/2023-01-01)
│       └── utils/                 # GeneOntology DAG, Annotation loader, label/type utilities
├── evaluate/
│   ├── evaluate.py                # CAFA-style wFmax, Smin, AUROC, and AUPR evaluation script
│   └── config/                    # Benchmark configs: test_gor.cfg, test_sp.cfg, test_tr.cfg, test_agent.cfg
├── dependency_file/
│   ├── go.npy                     # GO ID -> name & definition dictionary
│   └── proid2name_2024.npy        # UniProt accession -> protein name & synonym dictionary
├── testdata/                      # Benchmark datasets with candidate GO terms and literature context
│   ├── GOR2023/                   # Expert-linked literature benchmark (MFO / BPO / CCO)
│   ├── SP2024/                    # Automatic-retrieval Swiss-Prot 2024 update benchmark
│   ├── TR2024/                    # Sparse-literature TrEMBL 2024 benchmark
│   └── go-agent/                  # New Swiss-Prot v2025_03 benchmark (GOAgent comparison)
├── initial_predictions/           # Upstream AFP initial scores for end-to-end reproduction
│   ├── GOR2023/                   # GORetriever initial predictions
│   ├── SP2024/                    # Text-predictor initial predictions
│   ├── TR2024/                    # SVM-ESM2 sequence initial predictions
│   └── go-agent/                  # MLP+DS initial predictions
└── golden/                        # Propagated gold-standard annotations, protein IDs, and IC weights (IA.txt)
```

---

## Quick Start

### 1. Single-Term / Single-Protein Verification

Verify one or more candidate GO terms directly from text, a text file, or PubMed IDs:

```bash
# Verify a single GO term with inline literature text
python single_term_predict.py \
    --gpu 0 \
    --model_path whitneyyan0122/GOExplainer-Qwen3-8B \
    --protein_name P48545 \
    --goid GO:0015467 \
    --domain mf \
    --literature "G-protein mediated gating of inward-rectifier K+ channels. G-protein regulated inward-rectifier potassium channels (GIRK) are part of a superfamily of inward-rectifier K+ channels which includes seven family members."
```

Example output:
```text
====================================================================
GOReasoner Single-Term Verification
====================================================================
Protein           : G protein-activated inward rectifier potassium channel 4, GIRK-4, ...
GO Term           : GO:0015467 (MF)
Verdict           : True
JRJ Score ([-1,1]): +0.8543
JRJ Prob  ([0,1]) : 0.9271
Evidence          : "G-protein mediated gating of inward-rectifier K+ channels"
Reasoning         : GIRK-4 is explicitly described as a G-protein regulated inward-rectifier potassium channel, matching the GO term's definition of G-protein activated inward rectifier potassium channel activity.
====================================================================
```

You can also supply `--pmids 12345678,23456789 --email your@email.edu`, `--literature_file paper.txt`, or `--goids_file candidate_goids.txt --output result.json`.

---

### 2. Preparing Custom Batch Input Data

`GOReasoner.py` expects a JSON list of proteins with candidate GO terms and retrieved literature text (`desc`):

```json
[
  {
    "proid": "P48545",
    "go": [
      {"goid": "GO:0015467", "label": false},
      {"goid": "GO:0005242", "label": false}
    ],
    "desc": "Retrieved literature text or top-20 BM25 contextual chunks...",
    "pmids": ["12345678"]
  }
]
```

To convert a tab-separated candidate list (`protein_id<TAB>goid[<TAB>pmid1,pmid2[<TAB>literature_text]]`) into this JSON format:

```bash
python get_testdata.py \
    --input candidates.tsv \
    --output my_testdata.json \
    --desc_json protein_descriptions.json   # optional mapping: {proid: literature_text}
```

---

### 3. Stage 2: Batch Verification & Dynamic Propagation (`GOReasoner.py`)

Run GOExplainer with JRJ scoring and Ontology-Aware Dynamic Propagation (DPP):

```bash
python GOReasoner.py \
    --gpu 0 \
    --input_file testdata/SP2024/mf_with_desc.json \
    --output_file results/SP2024/mf_goreasoner.txt \
    --domain mf \
    --model_path whitneyyan0122/GOExplainer-Qwen3-8B
```

**Outputs created from the stem `results/SP2024/mf_goreasoner`:**
- `results/SP2024/mf_goreasoner.txt` — Sorted tab-separated predictions (`proid<TAB>goid<TAB>signed_jrj_score`) ready for evaluation.
- `results/SP2024/mf_goreasoner.json` — Detailed per-protein JSON containing binary verdict, quoted evidence, biological reasoning, and `DIG_score` (signed JRJ score in `[-1, 1]`).
- `results/SP2024/mf_goreasoner.npy` — Cached per-token log-probabilities and token IDs. Re-running with the same output path automatically resumes from cache and allows fast re-scoring with alternative JRJ hyperparameters.

**Useful options:**
- `--gpu_memory_utilization 0.80`: Recommended on 24 GB GPUs (default `0.85`).
- `--no_propagation`: Disable DPP and score every candidate term independently (no-DPP ablation).
- `--jrj_gamma 0.7 --jrj_min_k_ratio 0.4`: JRJ confidence hyperparameters (paper defaults).
- `--batch_size 32`: Candidate GO batch size per vLLM forward pass.
- `--seed 42`: Deterministic seed passed to vLLM sampling.

---

### 4. Stage 3: Consensus Fusion (`consensus_fusion.py`)

Combine upstream AFP initial predictions with GOExplainer JRJ scores:

#### Single-file mode (SP2024 / GOR2023 / GOAgent, `α = 1.0`)
```bash
python consensus_fusion.py \
    --init_res initial_predictions/SP2024/mf.txt \
    --refine_res results/SP2024/mf_goreasoner.json \
    --output results/SP2024/mf_fused.txt \
    --alpha 1.0
```

#### Single-file mode (TR2024 sparse-literature sequence-initialized, `α = 0.5`, neutralize insufficient evidence)
```bash
python consensus_fusion.py \
    --init_res initial_predictions/TR2024/mf.txt \
    --refine_res results/TR2024/mf_goreasoner.json \
    --output results/TR2024/mf_fused.txt \
    --alpha 0.5 \
    --neutralize_no
```

#### Directory mode (all three domains at once)
```bash
python consensus_fusion.py \
    --init_dir initial_predictions/SP2024 \
    --refine_dir results/SP2024 \
    --output_dir results/SP2024/consensus \
    --domains mf bp cc \
    --alpha 1.0
```

---

### 5. Evaluation (`evaluate/evaluate.py`)

Evaluate raw initial predictions, standalone GOExplainer predictions, or fused GOReasoner predictions against benchmark gold standards using CAFA-style **weighted Fmax (`wFmax`)**, **semantic distance (`Smin`)**, **AUROC**, and **AUPR**:

```bash
# SP2024 (Molecular Function)
python evaluate/evaluate.py evaluate/config/test_sp.cfg \
    --results initial_predictions/SP2024/mf.txt results/SP2024/mf_goreasoner.txt results/SP2024/mf_fused.txt \
    --domains mf

# GOR2023 (all domains)
python evaluate/evaluate.py evaluate/config/test_gor.cfg \
    --results results/GOR2023/mf_fused.txt results/GOR2023/bp_fused.txt results/GOR2023/cc_fused.txt

# TR2024 (all domains)
python evaluate/evaluate.py evaluate/config/test_tr.cfg \
    --results results/TR2024/mf_fused.txt results/TR2024/bp_fused.txt results/TR2024/cc_fused.txt

# GOAgent Swiss-Prot v2025_03 benchmark
python evaluate/evaluate.py evaluate/config/test_agent.cfg \
    --results results/go-agent/mf_fused.txt results/go-agent/bp_fused.txt results/go-agent/cc_fused.txt
```

Pass `--output_dir eval_details/` to export per-pair thresholded predictions (`exceed`, `T/F`, score) at the optimal `wFmax` cutoffs.

---

## Benchmark Results

### Main Benchmarks (`wFmax` ↑ / `Smin` ↓)

The table below summarizes the **manuscript-reported** performance of GOReasoner across four benchmarks. End-to-end reproduction with this codebase matches the reported metrics closely (within ~0.001–0.002 due to minor vLLM/CUDA numerical differences and unified JRJ scoring).

| Benchmark | Evidence Regime & Init | Fusion Settings | MFO `wFmax` (`Smin`) | BPO `wFmax` (`Smin`) | CCO `wFmax` (`Smin`) | Avg `wFmax` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **GOR2023** | Expert-linked text (GORetriever) | `--alpha 1.0` | **0.669** (8.843) | **0.557** (26.129) | **0.665** (7.298) | **0.630** |
| **SP2024** | Auto-retrieved Swiss-Prot (Text) | `--alpha 1.0` | 0.642 (7.045) | **0.345** (23.333) | **0.562** (6.327) | **0.516** |
| **TR2024** | Sparse-literature TrEMBL (SVM-ESM2) | `--alpha 0.5 --neutralize_no` | **0.634** (7.701) | **0.311** (19.276) | 0.435 (8.053) | **0.460** |
| **GOAgent** | New Swiss-Prot v2025_03 (MLP+DS) | `--alpha 1.0` | **0.722** (5.734) | **0.479** (24.687) | **0.738** (6.049) | **0.646** |

### Efficiency & Throughput
- On a single RTX 4090 D GPU with vLLM prefix caching enabled, GOReasoner processes ~7–9 seconds per protein (~12–20 candidate GO terms/protein in MFO).
- Ontology-Aware Dynamic Propagation (DPP) eliminates ~20–37% of redundant LLM calls (e.g., 37.0% call reduction on `SP2024/mf`: 1,982 calls vs. 3,145 total candidates) while maintaining or improving `wFmax` and `Smin`.

---

## Troubleshooting

- **Out of GPU memory (`Free memory ... less than desired GPU memory utilization`)**: Lower `--gpu_memory_utilization` (e.g., `0.80` on 24 GB GPUs or `0.55` on a shared 48 GB GPU) or reduce `--batch_size 16`.
- **vLLM multiprocessing / CUDA fork errors**: Do not initialize CUDA before launching `GOReasoner.py`. Select GPUs via `--gpu <id>` (which sets `CUDA_VISIBLE_DEVICES` before importing vLLM).
- **Hugging Face Hub connectivity**: If accessing from a restricted network, set `export HF_ENDPOINT=https://hf-mirror.com` or download the model locally and pass `--model_path /local/path/to/GOExplainer-Qwen3-8B`.
- **OpenBLAS thread warnings on high-core CPUs**: Prefix commands with `OPENBLAS_NUM_THREADS=1`.

---

## Citation

If you find GOReasoner useful in your research, please cite our manuscript:

```bibtex
@article{goreasoner2026,
  title   = {GOReasoner: Enabling Evidence-Grounded Verification for Protein Function Annotation with LLM},
  author  = {Yan, Hanyuan and Zhu, Shanfeng and others},
  journal = {Cell Systems (in revision)},
  year    = {2026}
}
```

## License

This project is released for academic and research use. Please refer to the repository license file and upstream model license (`Qwen/Qwen3-8B`) for full terms.
