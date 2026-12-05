
import gc
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pysr
from sklearn.metrics import r2_score

root = Path(sys.argv[1])
evaluation = Path(sys.argv[2])
stage = Path(__file__).resolve().parent
spec = json.loads(
    (evaluation / "evaluation_specification.json").read_text()
)
names = spec["parameter_order"]
lower = np.array(spec["lower_bounds"])
upper = np.array(spec["upper_bounds"])

with np.load(
    evaluation / "reference_stage/reference_spectra.npz",
    allow_pickle=False
) as data:
    X = data["X"].copy()
    truth = data["parameters"].copy()
    case_ids = data["case_ids"].copy()
    spectra = data["spectra"].copy()
    ell = data["ell"].copy()

frozen = np.load(evaluation / "evaluation_parameters.npy", allow_pickle=False)
assert X.shape == (200, 3000)
assert np.array_equal(truth, frozen)
assert np.array_equal(case_ids, np.arange(200))
assert np.array_equal(ell, np.arange(2, 1002))
assert np.array_equal(X, spectra.reshape(200, 3000))
assert np.isfinite(X).all()

spectral_scaler = joblib.load(root / "camb_spectra_scaler.pkl")
Z = spectral_scaler.transform(X)

p1, p2, p3 = [
    X[:, a:b].mean(axis=1)
    for a, b in spec["preprocessing"]["engineered_peak_slices"]
]
eps = 1e-12
features = np.column_stack([
    p1, p2, p3,
    p1/(p2+eps), p1/(p3+eps), p2/(p3+eps),
    (p1-p2)/(p1+p2+eps),
    (p1-p3)/(p1+p3+eps),
])
baryon_scaler = joblib.load(root / "omega_b_feature_scaler.pkl")
BZ = baryon_scaler.transform(features)
assert np.isfinite(Z).all() and np.isfinite(BZ).all()

predictions = {}
equations = []
for family in ["SR", "RandomForest", "MLP"]:
    matrix = np.full((200, 5), np.nan)
    for column, parameter in enumerate(names):
        print(f"Predicting {family}: {parameter}", flush=True)
        if family == "SR":
            entry = next(
                e for e in spec["symbolic_models"]
                if e["parameter"] == parameter
            )
            model = joblib.load(root / entry["file"])
            inputs = BZ if parameter == "omega_b" else Z
            row = entry["row_position"]
            equation = model.get_best(index=row)
            equations.append({
                "parameter": parameter,
                "file": entry["file"],
                "row_position": row,
                "equation": str(equation["equation"]),
            })
            values = model.predict(inputs, index=row)
        else:
            name = f"models/robustness/baseline_{family}_{parameter}.pkl"
            assert name in spec["baseline_model_files"]
            model = joblib.load(root / name)
            values = model.predict(Z)

        values = np.asarray(values, dtype=float).reshape(-1)
        assert values.shape == (200,)
        matrix[:, column] = values
        # Preserve completed predictions even if a later model fails.
        np.save(
            stage / f"{family}_{parameter}_predictions.npy",
            values, allow_pickle=False
        )
        del model
        gc.collect()

    predictions[family] = matrix

records = []
for family, matrix in predictions.items():
    for column, parameter in enumerate(names):
        pred = matrix[:, column]
        finite = np.isfinite(pred)
        below = finite & (pred < lower[column])
        above = finite & (pred > upper[column])
        record = {
            "model": family,
            "parameter": parameter,
            "n_total": 200,
            "n_nonfinite": int((~finite).sum()),
            "n_below_training_range": int(below.sum()),
            "n_above_training_range": int(above.sum()),
            "max_below_range_distance": (
                float(np.max(lower[column] - pred[below]))
                if below.any() else 0.0
            ),
            "max_above_range_distance": (
                float(np.max(pred[above] - upper[column]))
                if above.any() else 0.0
            ),
            "R2": None,
            "MAE": None,
            "RMSE": None,
            "maximum_absolute_error": None,
            "metric_population": "all 200 cases",
        }
        if finite.all():
            error = pred - truth[:, column]
            record.update({
                "R2": float(r2_score(truth[:, column], pred)),
                "MAE": float(np.mean(np.abs(error))),
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "maximum_absolute_error": float(np.max(np.abs(error))),
            })
        else:
            record["metric_population"] = (
                "full-population metrics unavailable: nonfinite predictions"
            )
        records.append(record)

with np.errstate(over="ignore", invalid="ignore"):
    scores = np.sqrt(np.mean(
        ((predictions["SR"] - truth)/(upper-lower))**2, axis=1
    ))
scores[~np.isfinite(scores)] = np.inf
order = np.lexsort((case_ids, scores))
positions = spec["representative_cases"]["sorted_positions_zero_based"]
selected = order[np.array(positions)]

selection = []
for quantile, position, case in zip(
    spec["representative_cases"]["quantiles"], positions, selected
):
    selection.append({
        "quantile_label": quantile,
        "sorted_position_zero_based": position,
        "case_id": int(case),
        "joint_normalized_parameter_RMSE": (
            float(scores[case]) if np.isfinite(scores[case]) else None
        ),
        "ranking_score_nonfinite": bool(not np.isfinite(scores[case])),
    })

np.savez_compressed(
    stage / "predictions.npz",
    case_ids=case_ids,
    truth=truth,
    SR=predictions["SR"],
    RandomForest=predictions["RandomForest"],
    MLP=predictions["MLP"],
    SR_joint_parameter_scores=scores,
    sorted_case_ids=order,
    selected_case_ids=selected,
)
pd.DataFrame(records).to_csv(stage / "parameter_metrics.csv", index=False)
(stage / "parameter_metrics.json").write_text(
    json.dumps(records, indent=2, allow_nan=False) + "\n"
)
(stage / "selected_cases.json").write_text(
    json.dumps(selection, indent=2, allow_nan=False) + "\n"
)
(stage / "selected_equations.json").write_text(
    json.dumps(equations, indent=2) + "\n"
)
(stage / "completion.json").write_text(json.dumps({
    "status": "PASS",
    "meaning": "Inference and metric calculation completed; not an accuracy threshold.",
    "models_evaluated": 15,
    "cases_per_model": 200,
    "new_CAMB_calls": 0,
    "training_performed": False,
}, indent=2) + "\n")

print("\nINDEPENDENT PARAMETER METRICS")
print(pd.DataFrame(records)[[
    "model", "parameter", "R2", "MAE", "RMSE",
    "n_nonfinite", "n_below_training_range", "n_above_training_range"
]].to_string(index=False))
print("\nSELECTED CASES")
print(json.dumps(selection, indent=2))
