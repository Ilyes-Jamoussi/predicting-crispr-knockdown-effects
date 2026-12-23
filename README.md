# Predicting CRISPR Knockdown Effects

Knocking down a gene changes the expression of many other genes. This project predicts that response in one
cell line from the responses measured in other cell lines.

## Results

Mean Pearson correlation between predicted and measured responses, under 10-fold cross-validation:

| Model | Correlation |
| --- | --- |
| Baseline (mean response in the other cell lines) | 0.44 |
| This project | 0.66 |

## Method

The model has two stages.

1. **Whole responses.** Three models each predict the full response to a knockdown: kernel ridge regression,
   a low-rank Gaussian model and a neural network. A linear blend combines them.
2. **Gene by gene.** A neural network and gradient-boosted trees refine that prediction for each gene. The
   final prediction is a weighted average of the two.

Cross-validation mirrors the test setting: a held-out knockdown keeps its measurements in the other cell lines.
Every model is fitted on the training folds only, and a test checks that no prediction depends on held-out
responses.

## Usage

```bash
pip install -r requirements.txt
python -m pytest knockdown/test_checks.py
python -m knockdown.run --fresh
```

`run.py` prints the cross-validated score of every model and writes the test predictions to
`predictions.csv`. A full run takes about 50 minutes on a 10-core laptop with a GPU.

## Data

The dataset is derived from public Perturb-seq experiments. Its licence does not allow redistribution, so it is
not included: the code expects its files in `data/`.

## Code

| Files in `knockdown/` | Role |
| --- | --- |
| `run.py` | Entry point |
| `config.py` | Paths, seeds and hyper-parameters |
| `data.py`, `validation.py`, `baseline.py` | Data, metric, cross-validation and baseline |
| `kernel.py`, `gaussian.py`, `net.py`, `stack.py` | Stage 1 |
| `pairs.py`, `direct.py`, `rownet.py`, `gbm.py`, `stage2.py`, `blend.py` | Stage 2 |
| `loss.py` | Training objective of the networks |
| `test_checks.py` | Tests |
