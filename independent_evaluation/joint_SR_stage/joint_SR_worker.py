
import json
import sys
import time
from pathlib import Path

import camb
import numpy as np

evaluation = Path(sys.argv[1])
stage = Path(sys.argv[2])
case = int(sys.argv[3])
assert camb.__version__ == "1.6.2"

with np.load(
    evaluation / "prediction_stage/predictions.npz", allow_pickle=False
) as data:
    parameters = data["SR"][case].copy()
assert np.isfinite(parameters).all()
ns, log_As, omega_b, omega_cdm, tau = map(float, parameters)

prefix = stage / f"case_{case:03d}"
prefix.with_suffix(".input.json").write_text(
    json.dumps({
        "case_id": case,
        "parameter_source": "all five fixed symbolic predictions",
        "parameters": parameters.tolist(),
    }, indent=2) + "\n"
)

pars = camb.CAMBparams()
pars.set_cosmology(
    H0=67.5, ombh2=omega_b, omch2=omega_cdm, tau=tau
)
pars.InitPower.set_params(As=np.exp(log_As)/1e10, ns=ns)
pars.WantScalars = True
pars.WantTensors = False
pars.DoLensing = False
pars.set_for_lmax(1002, lens_potential_accuracy=0)
prefix.with_suffix(".parameters.txt").write_text(str(pars) + "\n")

start = time.perf_counter()
results = camb.get_results(pars)
cls = results.get_unlensed_scalar_cls(
    lmax=1001, CMB_unit="muK", raw_cl=True
)
spectra = np.stack([
    cls[2:1002, 0], cls[2:1002, 3], cls[2:1002, 1]
])
assert spectra.shape == (3, 1000)
assert np.isfinite(spectra).all()
np.save(prefix.with_suffix(".npy"), spectra, allow_pickle=False)
prefix.with_suffix(".timing.json").write_text(
    json.dumps({"camb_seconds": time.perf_counter()-start}) + "\n"
)
