"""Check a cold, dense standalone read with the projected type-II material settings."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from write_model_loaded import wave
from write_model import F, N, native_encoder
from type_ii import pair_aperture
from aperture import Coupon, strength
from stationary_material import MaterialBanks
import bus_loaded

HERE = Path(__file__).resolve().parent


def selected_fixture():
    options = json.loads((HERE.parent / "rf9-selected-heldout-L2.json").read_text())["options"]
    options.update(n=N, rails=1)
    captured = []
    class Captured(Exception):
        pass
    def capture(c, w, device, *, o, ch):
        captured.append((c.copy(), device, o))
        raise Captured()
    with patch.object(wave,"RestoredBank",capture):
        try:
            wave.run(SimpleNamespace(**options))
        except Captured:
            pass
    return captured[0], options


def material_fixture(length):
    (c, device, opa), options = selected_fixture()
    basis = (wave.pair_code(F, "flat").conj().T @ native_encoder()).real
    guide = Coupon(length_mm=length, segments=1, native_db_cm=.5, high_db_cm=1., eta=5.6)
    class Core(MaterialBanks):
        def __init__(self, config, W, seed):
            super().__init__(config, W, seed, coupon=guide)
    class Tile(wave.RestoredBank, Core):
        pass

    def compile_weights(W):
        # The material constructor originally used a 25 GHz clock.
        with patch.object(bus_loaded,"strength",lambda d,_: strength(d,options["pitch"])):
            sim = Tile(c,basis@W@basis.T,device,o=opa,ch=None)
        sim.pumps = np.asarray(sim.pumps)*10**(options["mask_db"]/20)
        return sim

    return guide, options, basis, compile_weights


def run():
    records = []
    for length in (.35,.75,4.,5.):
        guide, options, basis, compile_weights = material_fixture(length)
        for seed in (56113, 64921, 18334, 88769):
            rng = np.random.default_rng(seed)
            W = wave.make_w(rng,N,"dense")
            x = rng.uniform(-np.sqrt(3),np.sqrt(3),(4,N))
            row = dict(length_mm=length,seed=seed,slope_per_pj=strength(guide,options["pitch"]),
                       min_absolute_pair_field=float(abs(pair_aperture(length)).min()))
            try:
                sim = compile_weights(W)
                row["peak_normalized_compiled_field"]=float(np.max(abs(sim.pumps)))
                fields=sim.encode(x@basis.T)
                raw, _, _ = sim.flow(fields,None,None,np.random.default_rng(seed+1),training=True)
                _,clean,*_ = sim.amplifier(raw,None,np.random.default_rng(seed+2))
                decoded = (sim.decode(clean) @ basis).real
                target = x @ W.T
                row["decoded_dense_read_nrmse"]=float(np.linalg.norm(decoded-target)/np.linalg.norm(target))
                row["cold_matrix_waveguide_pump_pj_pre_trim"]=float(sim.total_launch_optical_pj)
            except ValueError as e:
                row["rejected"] = str(e)
            records.append(row)
            print(length,seed,row.get("rejected",row.get("decoded_dense_read_nrmse")),flush=True)
    return dict(scope="Standalone 128 x 128, two 66-slot banks. 43 dB, 6.5 mm OPA setting, 9 mm RF, 200 ps lap and 150000 photons per unit. Old RF model for loop gates, zero unknown selector/coupler excess, flat separate return dispersion and perfectly prepared optical inputs. One fixed device seed, four fresh row-normalized dense matrices, four probes per matrix. Native vacuum/drive jitter suppressed and clean output scored. No fitted output rescaling. This is an optimistic material-specific cold forward test, separate from associative writes and memory retention. A compiler rejection identifies its operating range only.",
                group_index_and_material_source="../../../spatial-awgr-4h/material/aperture.py",
                settings_source="../rf9-selected-heldout-L2.json",pitch_GHz=24,
                guide_efficiency_per_W_cm2=5.6,records=records)


if __name__ == "__main__":
    (HERE/"type_ii_read.json").write_text(json.dumps(run(),indent=2,allow_nan=False)+"\n")
