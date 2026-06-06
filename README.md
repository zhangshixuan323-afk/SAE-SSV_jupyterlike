# SAE-SSV_jupyterlike

Clean Python runnable flow for SAE-SSV experiments aligned with the Gemma-style
reference notebook path.

This repository is a trimmed baseline implementation extracted from a larger
experimental workspace. It keeps the Python training, generation, and evaluation
path, but intentionally excludes historical runs, checkpoints, caches, server
playbooks, and local analysis artifacts.

The original SAE-SSV project is licensed under MIT. This clean repo preserves
that license and focuses on a reproducible Python workflow.

## What This Repo Runs

Default training uses:

- Base model: `gemma-2-9b`
- SAE release: `gemma-scope-9b-pt-res-canonical`
- Pipeline mode: `paper_baseline`
- Tasks: `sentiment`, `truthfulness`, `politics`
- Steering scales: `4.0, 6.0, -4.0, -6.0`

Task-specific Gemma Scope SAE layers:

| Task | SAE layer | SAE id |
| --- | ---: | --- |
| `sentiment` | 20 | `layer_20/width_16k/canonical` |
| `truthfulness` | 26 | `layer_26/width_16k/canonical` |
| `politics` | 20 | `layer_20/width_16k/canonical` |

Evaluation defaults to `Qwen/Qwen3.5-9B` through vLLM. Earlier notebook/paper
evaluation code used `gpt-4o-mini`; this repo keeps the local-GPU Qwen path as
the default runnable setup.

## Install

Python 3.10 is recommended.

```bash
conda create -n sae-ssv python=3.10 -y
conda activate sae-ssv
pip install -r requirements.txt
```

Gemma and Gemma Scope assets are downloaded through Hugging Face. Make sure your
environment has access to the required gated model, for example:

```bash
export HF_TOKEN=/path/or/token/value
```

or log in with the Hugging Face CLI before running.

## Train And Generate

Run sentiment baseline:

```bash
python sae_probe.py --dataset-type sentiment --pipeline-mode paper_baseline --experiment-tag gemma_sentiment_baseline
```

Other tasks:

```bash
python sae_probe.py --dataset-type truthfulness --pipeline-mode paper_baseline --experiment-tag gemma_truthfulness_baseline
python sae_probe.py --dataset-type politics --pipeline-mode paper_baseline --experiment-tag gemma_politics_baseline
```

To limit generation during a smoke run:

```bash
python sae_probe.py --dataset-type sentiment --generation-test-samples 20 --experiment-tag smoke_sentiment
```

Outputs are written under:

```text
runs/<EXPERIMENT_TAG>/probe_results/
```

Important files include:

- `{task}_important_dimensions.npy`
- `{task}_ssv_results.pt`
- `generation_results.json`
- `final_stage1_metadata.json`

## Evaluate

Evaluate a generated run with the default Qwen vLLM judge:

```bash
python Evaluation.py --task-type sentiment --experiment-tag gemma_sentiment_baseline --eval-scales 4,6,-4,-6
```

Evaluation outputs are written under:

```text
runs/<EXPERIMENT_TAG>/eval_results/
```

You can control judge GPU memory usage if needed:

```bash
export SAE_SSV_EVAL_GPU_MEMORY_UTILIZATION=0.6
python Evaluation.py --task-type sentiment --experiment-tag gemma_sentiment_baseline --eval-scales 4,6,-4,-6
```

## Tests

The lightweight tests are static/unit checks and do not download models.

```bash
python -m unittest tests.test_paper_alignment tests.test_evaluator_pairwise tests.test_distributed_utils tests.test_utils_environment tests.test_ssv_trainer_optimizer
```

## Notes

- This repository does not include the reference notebook itself.
- It does not include any generated outputs, checkpoints, latent caches, or
  historical experiment artifacts.
- Advanced experimental modes may still exist internally, but the documented
  first-class path is the Jupyter-aligned `paper_baseline` Python workflow.
