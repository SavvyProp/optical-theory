"""Send independent inputs that concentrate the first exact result onto one rail."""
from contextlib import contextmanager
import inspect
import math
from unittest.mock import patch

import numpy as np
from scipy.linalg import hadamard


def panel(options, n, width):
    # Both full, normalized, dense matrices are materialized and compiled by the
    # ordinary optical compiler. Random signs and row/column permutations are
    # different for each stage. No fast digital Hadamard is used for inference.
    base = hadamard(n, dtype=float)/math.sqrt(n)
    matrices = []
    for stage in range(2):
        rng = np.random.default_rng(options.seed+89017+stage)
        signs = rng.choice([-1.,1.], size=(2,n))
        matrices.append(signs[0][:,None]*base[rng.permutation(n),:][:,rng.permutation(n)]*signs[1])
    rng = np.random.default_rng(options.seed+721)
    desired = np.zeros((options.calls,n))
    for i in range(options.calls):
        rail = i % (n//width)
        sample = rng.normal(size=width)
        desired[i,rail*width:(rail+1)*width] = sample * (math.sqrt(n)/np.linalg.norm(sample))
    inputs = options.amplitude*(desired @ matrices[0])
    if not np.allclose(inputs @ matrices[0].T, options.amplitude*desired,atol=1e-11):
        raise ArithmeticError("Focused matrix panel failed its exact reference.")
    return inputs, matrices


@contextmanager
def workload(wave, selected):
    if selected != "independent-focus":
        yield
        return
    src = inspect.getsource(wave.run)
    edits = {
        "truth=rng_input.uniform(-np.sqrt(3),np.sqrt(3),(a.calls,n))*a.amplitude":
            "truth,matrix_panel=independent_focus_panel(a,n,d)",
        "else:w=make_w(rng_W,n,'dense')": "else:w=matrix_panel[stage]",
    }
    for old,new in edits.items():
        if src.count(old)!=1:
            raise ValueError("The archived input/matrix generator changed.")
        src=src.replace(old,new)
    namespace={}
    exec(compile(src,"independent full-matrix row-focus workload","exec"),vars(wave),namespace)
    with patch.object(wave,"run",namespace["run"]), patch.object(wave,"independent_focus_panel",panel,create=True):
        yield
