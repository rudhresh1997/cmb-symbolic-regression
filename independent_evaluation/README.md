# Independent CMB evaluation

This directory contains the frozen 200-case evaluation population,
archived model predictions and metrics, and the CAMB spectra and
reconstructions used for the revision figures.

## Verify the archived results and regenerate figures

From the repository root, use the evaluation Python environment:

```bash
output="$(mktemp -d "${TMPDIR:-/tmp}/cmb-figures.XXXXXX")"
python independent_evaluation/verify_and_plot.py independent_evaluation "$output"
```

The verifier writes `verification_results.json` and four figures in PDF
and PNG formats. Use the archived predictions with the archived CAMB
reconstructions to preserve the verifier's exact consistency checks.

## Rerun parameter predictions

Run on a temporary copy because the prediction script writes to its
input directory:

```bash
rerun="$(mktemp -d "${TMPDIR:-/tmp}/cmb-predictions.XXXXXX")"
cp -R independent_evaluation/. "$rerun/"
python "$rerun/prediction_stage/evaluate_models.py" "$PWD" "$rerun"
```

The verified rerun agreed with all 3,000 archived predictions within an
absolute tolerance of 1e-12. The largest observed difference was 1.776e-15.

The rerun used Python 3.12.11, NumPy 2.3.2, joblib 1.5.1, scikit-learn
1.7.1, and PySR 1.5.9. Figure generation also uses Matplotlib. Both
commands start from archived CAMB spectra. The included CAMB workers
operate on individual cases or diagnostic tasks.
