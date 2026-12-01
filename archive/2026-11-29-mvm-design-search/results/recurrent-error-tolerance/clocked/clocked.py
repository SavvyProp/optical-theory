"""Train a causal dot-product head using clock gain 1/(features * position)."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"learned"))
import next_character as lm


class ClockedBlock(lm.Block):
    def forward(self, x, mac=0., storage=0., write=0., rng=None, mode="parallel", read=0.):
        batch, time, _ = x.shape
        q, k, v = self.qkv(self.ln(x)).split((lm.HEADS*lm.FEATURES,lm.HEADS*lm.FEATURES,lm.DIM), dim=-1)
        q, k, v = [lm.jitter(y,mac,rng).reshape(batch,time,lm.HEADS,-1).transpose(1,2) for y in (q,k,v)]
        q, k = F.elu(q)+1.001, F.elu(k)+1.001
        divisor = lm.FEATURES * torch.arange(1,time+1).reshape(1,1,time,1)
        if mode == "current_only":
            y = ((q*k).sum(-1,keepdim=True)/lm.FEATURES)*v
        elif mode == "parallel":
            y = ((q @ k.transpose(-1,-2)).tril() @ v) / divisor
            y = lm.jitter(y,read,rng)
        else:
            state = torch.zeros(batch,lm.HEADS,lm.FEATURES,lm.DIM//lm.HEADS)
            outputs = []
            for pos in range(time):
                state = lm.jitter(state,storage,rng,(-2,-1))
                added = k[:,:,pos].unsqueeze(-1)*v[:,:,pos].unsqueeze(-2)
                state = state + lm.jitter(added,write,rng,(-2,-1))
                numer = torch.einsum("bhf,bhfd->bhd",q[:,:,pos],state)
                outputs.append(lm.jitter(numer,read,rng)/(lm.FEATURES*(1+pos)))
            y = torch.stack(outputs,2)
        merged = y.transpose(1,2).reshape(batch,time,lm.DIM)
        x = x + lm.jitter(self.project(merged),mac,rng)
        h = F.gelu(lm.jitter(self.feed(self.ln_ff(x)),mac,rng))
        return x + lm.jitter(self.back(h),mac,rng)


CASES = {
    "clean":("parallel",0.,0.,0.,0.),
    "current_only_at_t1":("current_only",0.,0.,0.,0.),
    "sequential_clean":("sequential",0.,0.,0.,0.),
    "old_state_005":("sequential",0.,.05,0.,0.),
    "old_state_015":("sequential",0.,.15,0.,0.),
    "old_state_015_read_010":("sequential",0.,.15,0.,.10),
    "all_dense_010":("parallel",.10,0.,0.,0.),
    "old_state_015_all_dense_010":("sequential",.10,.15,0.,0.),
    "old_state_015_all_dense_write_read_010":("sequential",.10,.15,.10,.10),
    "old_state_015_all_dense_write_read_016":("sequential",.16,.15,.16,.16),
    "read_010":("parallel",0.,0.,0.,.10),
}


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    normalized = json.loads((lm.OUT/"next_character.json").read_text())
    length = normalized["test_window"]
    (train,test), meta = lm.corpus(Path("/usr/lib/python3.10"))
    assert meta == normalized["corpus"]
    rng = torch.Generator().manual_seed(21154)
    starts = torch.randperm((len(test)-1)//(length+1),generator=rng)[:normalized["test_windows"]]*(length+1)
    fingerprint = lm.digest(starts.numpy().tobytes())
    assert fingerprint == normalized["test_window_starts_sha256"]
    windows = lm.window(test,starts,length)
    report = dict(corpus=meta,test_window_starts_sha256=fingerprint, test_windows=len(windows),test_length=length,
                  train_steps=normalized["steps"],train_length=lm.LENGTH,train_batch=normalized["train_batch"],
                  torch_version=torch.__version__,model="Two retrained residual blocks, positive features ELU+1.001, three heads, eight features each. One state S=sum k v^T; y=q^T S/(F*t) in each head. Exact fixed clock gain, no stored normalizer. All other layers, initialization, optimizer, batch samples, two training seeds and evaluation windows identical to learned/next_character. Current-only resets state and position to 1 every character. Optical noise is iid isotropic relative RMS, freshly injected into the old full S before each token, attention read after q^T S once per attention head per token per layer, or every dense projection as indicated. A clean source gain and ideal clock assumed; no physical field budget.",settings=CASES,runs=[])
    with patch.object(lm,"Block",ClockedBlock):
        for seed in (125,217):
            model = lm.train(train,seed,report["train_steps"],report["train_batch"])
            report["n_parameters"] = sum(p.numel() for p in model.parameters())
            assert report["n_parameters"] == normalized["model"]["trainable_parameters"]
            results = {}
            ref = None
            for label, case in CASES.items():
                metrics, raw = lm.evaluate(model,windows,case,seed+11801,ref)
                if label == "clean":
                    ref = raw
                if label == "sequential_clean":
                    assert (raw-ref).abs().max()<5e-5
                results[label] = {span:metrics[span] for span in ("all","last32","first32")}
                print(seed,label,metrics["all"],flush=True)
            report["runs"].append(dict(seed=seed,settings=results))
    (HERE/"clocked.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
