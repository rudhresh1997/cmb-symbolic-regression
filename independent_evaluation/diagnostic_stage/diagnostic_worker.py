
import json
import sys
import time
from pathlib import Path
import camb
import numpy as np

stage = Path(sys.argv[1])
index = int(sys.argv[2])
task = json.loads((stage/"tasks.json").read_text())[index]
assert camb.__version__ == "1.6.2"
ns, log_As, wb, wc, tau = task["parameters"]
pars = camb.CAMBparams()
pars.set_cosmology(H0=67.5, ombh2=wb, omch2=wc, tau=tau)
pars.InitPower.set_params(As=np.exp(log_As)/1e10, ns=ns)
pars.WantScalars = True
pars.WantTensors = False
pars.DoLensing = False
pars.set_for_lmax(1002, lens_potential_accuracy=0)
(stage/f"task_{index:02d}.parameters.txt").write_text(str(pars)+"\n")
start = time.perf_counter()
results = camb.get_results(pars)
cls = results.get_unlensed_scalar_cls(
    lmax=1001, CMB_unit="muK", raw_cl=True
)
spectra = np.stack([cls[2:1002,0], cls[2:1002,3], cls[2:1002,1]])
assert spectra.shape == (3,1000) and np.isfinite(spectra).all()
np.save(stage/f"task_{index:02d}.npy", spectra, allow_pickle=False)
(stage/f"task_{index:02d}.timing.json").write_text(
    json.dumps({"camb_seconds": time.perf_counter()-start})+"\n"
)
