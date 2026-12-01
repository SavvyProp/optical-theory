"""Train and replay a small normalized causal linear-attention language model on CPU.

python next_character.py --torch-threads 2
"""
import argparse
import ast
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parent
VOCAB = 98  # newline, ASCII 32..126, unknown (96), document separator (97)
DIM, HEADS, FEATURES, DEPTH = 48, 3, 8, 2
LENGTH = 64


def digest(s):
    return hashlib.sha256(s).hexdigest()


def corpus(root):
    """Canonicalize and deduplicate complete docstrings before splitting by source module."""
    strings = {}
    for p in sorted(root.rglob("*.py")):
        rel = p.relative_to(root)
        if set(rel.parts) & {"test", "tests", "site-packages", "dist-packages", "idle_test", "ensurepip", "__pycache__"}:
            continue
        try:
            tree = ast.parse(p.read_bytes())
        except (SyntaxError, UnicodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                doc = ast.get_docstring(node)
                if doc:
                    doc = " ".join(doc.split())
                    if len(doc) >= 40 and doc not in strings:
                        strings[doc] = str(rel)
    split = ([], [])
    modules = (set(), set())
    for doc, rel in strings.items():
        i = int(digest(rel.encode())[:8], 16) % 8 == 0
        codes = [ord(c) - 31 if 32 <= ord(c) <= 126 else 96 for c in doc]
        split[i].append(bytes([97] + codes + [0]))
        modules[i].add(rel)
    # No test text is used for training. Include hashes to permit comparison across Python builds.
    buffers = [b"".join(parts) for parts in split]
    metadata = {"sha256": [digest(b) for b in buffers], "characters": list(map(len, buffers)),
                "files": list(map(len, modules)), "docstrings": list(map(len, split)),
                "deduplication": "Entire case-sensitive docstrings; modules assigned by SHA-256(relative path) mod 8."}
    return [torch.frombuffer(bytearray(b), dtype=torch.uint8) for b in buffers], metadata


def jitter(y, rms, rng, dims=(-1,)):
    if not rms:
        return y
    unit = torch.randn(y.shape, generator=rng, dtype=y.dtype)
    scale = y.square().mean(dims, keepdim=True).sqrt()
    return y + rms * scale * unit


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(DIM)
        self.ln_ff = nn.LayerNorm(DIM)
        self.qkv = nn.Linear(DIM, HEADS*FEATURES*2 + DIM)
        self.project = nn.Linear(DIM, DIM)
        self.feed = nn.Linear(DIM, DIM*2)
        self.back = nn.Linear(DIM*2, DIM)

    def forward(self, x, mac=0., storage=0., write=0., rng=None, mode="parallel", read=0.):
        b, t, _ = x.shape
        vals = self.qkv(self.ln(x)).split((HEADS*FEATURES, HEADS*FEATURES, DIM), dim=-1)
        q, k, v = [jitter(y,mac,rng).reshape(b,t,HEADS,-1).transpose(1,2) for y in vals]
        q, k = F.elu(q)+1.001, F.elu(k)+1.001
        if mode == "parallel":
            a = (q @ k.transpose(-1,-2)).tril()
            y = a @ v / a.sum(-1,keepdim=True)
        elif mode == 'direct_kv':
            # Each K,V token is perturbed once when written. Every subsequent
            # query reads the same fixed fields; no aging or recirculation noise.
            k, v = jitter(k,storage,rng), jitter(v,storage,rng)
            a = (q @ k.transpose(-1,-2)).tril()
            count = torch.arange(1,t+1).reshape(1,1,t,1)
            scale = (a.square().sum(-1,keepdim=True)/count).sqrt()
            if read:
                a = a + read*scale*torch.randn(a.shape,generator=rng).tril()
            den = a.sum(-1,keepdim=True)
            self.clamped_dens += int((den<=1e-5).sum())
            y = jitter(a @ v,read,rng) / den.clamp_min(1e-5)
        elif mode == "current_only":
            y = v
        else:
            s = torch.zeros(b, HEADS, FEATURES, DIM//HEADS)
            z = torch.zeros(b, HEADS, FEATURES)
            refresh = int(mode.split('_')[-1]) if mode.startswith('refresh_') else 0
            z_rms = float(mode.removeprefix('normalizer_')) if mode.startswith('normalizer_') else storage
            if refresh:
                exact_s, exact_z = s.clone(), z.clone()
            result = []
            for t_ in range(t):
                # Gaussian per-retention noise relative to the current (already noisy) old
                # state. Rescale K-sum separately because its units differ from those of KV.
                if mode not in ('snapshot','state_norm_only'):
                    s = jitter(s,storage,rng,(-2,-1))
                if mode not in ('snapshot','state_value_only'):
                    z = jitter(z,z_rms,rng)
                kt, vt, qt = k[:,:,t_],v[:,:,t_],q[:,:,t_]
                ds = kt.unsqueeze(-1)*vt.unsqueeze(-2)
                s = s + jitter(ds,write,rng,(-2,-1))
                z = z + jitter(kt,write,rng)
                if refresh:
                    exact_s, exact_z = exact_s + ds, exact_z + kt
                    if (t_ + 1) % refresh == 0:
                        s, z = exact_s.clone(), exact_z.clone()
                sr = jitter(s,storage,rng,(-2,-1)) if mode == 'snapshot' else s
                zr = jitter(z,storage,rng) if mode == 'snapshot' else z
                num = torch.einsum('bhf,bhfd->bhd',qt,sr)
                den = (qt*zr).sum(-1,keepdim=True)
                if torch.any(den <= 1e-5):
                    self.negative_dens += int((den<=1e-5).sum())
                num = jitter(num,read,rng)
                den = jitter(den,read,rng)
                if torch.any(den <= 1e-5):
                    self.clamped_dens += int((den<=1e-5).sum())
                y = num/den.clamp_min(1e-5)
                result.append(y)
            y = torch.stack(result,2)
        merged = y.transpose(1,2).reshape(b,t,DIM)
        x = x+jitter(self.project(merged),mac,rng)
        h = F.gelu(jitter(self.feed(self.ln_ff(x)),mac,rng))
        return x+jitter(self.back(h),mac,rng)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(VOCAB, DIM)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.final = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, VOCAB)

    def forward(self, ids, mac=0., storage=0., write=0., rng=None, mode="parallel", read=0.):
        x = self.embed(ids)
        for block in self.blocks:
            x = block(x,mac,storage,write,rng,mode,read)
        return jitter(self.head(self.final(x)),mac,rng)


def window(data,starts,length):
    ix = starts[:,None] + torch.arange(length+1)
    return data[ix].long()


def train(data,seed,steps,batch):
    torch.manual_seed(seed)
    model = Predictor()
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    rng = torch.Generator().manual_seed(seed+100)
    for step in range(steps):
        starts = torch.randint(len(data)-LENGTH,(batch,),generator=rng)
        w = window(data,starts,LENGTH)
        logits = model(w[:,:-1])
        cost = F.cross_entropy(logits.reshape(-1,VOCAB),w[:,1:].reshape(-1))
        opt.zero_grad()
        cost.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if (step+1)%100==0:
            print("train",seed,step+1,round(float(cost.detach()),4),flush=True)
    return model.eval()


def perturbed_matrices(model, sigma, device_seed):
    """At each dense MVM output, apply a fixed I+sigma*Q with Q orthogonal."""
    device = deepcopy(model)
    rng = torch.Generator().manual_seed(device_seed)
    qkv_layers = {block.qkv for block in device.blocks}
    for layer in device.modules():
        if not isinstance(layer, nn.Linear):
            continue
        # Each q/k/v marginal sees the commanded relative product error separately.
        dims = (layer.out_features,)
        if layer in qkv_layers:
            dims = (HEADS*FEATURES, HEADS*FEATURES, DIM)
        mat = []
        for dim in dims:
            q, r = torch.linalg.qr(torch.randn(dim,dim,generator=rng))
            mat.append(torch.eye(dim)+sigma*q*torch.sign(r.diagonal()).unsqueeze(0))
        mix = torch.block_diag(*mat)
        layer.weight.copy_(mix @ layer.weight)
        layer.bias.copy_(mix @ layer.bias)
    return device


@torch.no_grad()
def evaluate(model,test_windows,setting,seed,ref):
    mode, mac, storage, write, read = setting
    rng = torch.Generator().manual_seed(seed)
    if mode == 'fixed_dense':
        model = perturbed_matrices(model,mac,seed)
        mode, mac = 'parallel', 0.
    correct=[]
    losses=[]
    for block in model.blocks:
        block.negative_dens = 0
        block.clamped_dens = 0
    for batch in test_windows.split(24):
        targets = batch[:,1:]
        pred = model(batch[:,:-1],mac,storage,write,rng,mode,read)
        ce = F.cross_entropy(pred.reshape(-1,VOCAB),targets.reshape(-1),reduction="none").reshape_as(targets)
        correct.append(pred.argmax(-1)==targets)
        losses.append(ce)
    ok = torch.cat(correct); losses=torch.cat(losses)
    result = {}
    spans = [('all',slice(None)),('last32',slice(-32,None)),('first32',slice(0,32))]
    for label, span in spans:
        c = losses[:,span].mean(-1)
        result[label] = {"ce_nats":float(c.mean()),"ppl":math.exp(float(c.mean())),
                         "top1":float(ok[:,span].float().mean())}
        if ref is not None:
            diff = (losses[:,span]-ref[:,span]).mean(-1)
            result[label]["delta_ce_nats"] = float(diff.mean())
            result[label]["window_se_delta"] = float(diff.std()/math.sqrt(len(diff)))
    result['nonpositive_state_denominator_before_read_noise'] = sum(b.negative_dens for b in model.blocks)
    result['denominator_clamps_total'] = sum(b.clamped_dens for b in model.blocks)
    return result, losses


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stdlib',type=Path,default=Path('/usr/lib/python3.10'))
    ap.add_argument('--torch-threads',default=2,type=int)
    ap.add_argument('--steps',type=int,default=400)
    ap.add_argument('--seeds',nargs='+',type=int,default=[125,217])
    ap.add_argument('--test-windows',type=int,default=192)
    ap.add_argument('--length',type=int,default=128)
    ap.add_argument('--output',type=Path,default=OUT/'next_character.json')
    args=ap.parse_args()
    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    (tr,te),meta=corpus(args.stdlib)
    rng=torch.Generator().manual_seed(21154)
    # Distinct nonoverlapping windows, selected before the optical noise is drawn.
    starts=torch.randperm((len(te)-1)//(args.length+1),generator=rng)[:args.test_windows]*(args.length+1)
    windows=window(te,starts,args.length)
    conditions = [('clean',('parallel',0.,0.,0.,0.)),('current_token_only',('current_only',0.,0.,0.,0.)),
                  ('sequential_control',('sequential',0.,0.,0.,0.))]
    for sig in [.03,.05,.06,.07,.08,.10,.15,.20]:
        conditions.append((f'old_state_{sig:.2f}',('sequential',0.,sig,0.,0.)))
    for sig in [.10,.16]:
        conditions.append((f'dense_mvm_{sig:.2f}',('parallel',sig,0.,0.,0.)))
        conditions.append((f'fixed_dense_mvm_{sig:.2f}',('fixed_dense',sig,0.,0.,0.)))
        conditions.append((f'new_write_{sig:.2f}',('sequential',0.,0.,sig,0.)))
        conditions.append((f'attention_read_{sig:.2f}',('sequential',0.,0.,0.,sig)))
        conditions.append((f'direct_products_{sig:.2f}',('direct_kv',0.,0.,0.,sig)))
        conditions.append((f'direct_all_dense_and_products_{sig:.2f}',('direct_kv',sig,0.,0.,sig)))
    conditions.append(('dense_0.16_state_0.15',('sequential',.16,.15,0.,0.)))
    conditions.append(('direct_kv_storage_only_0.15',('direct_kv',0.,.15,0.,0.)))
    conditions.append(('direct_products_0.16_stored_kv_0.15',('direct_kv',0.,.15,0.,.16)))
    conditions.append(('direct_all_dense_products_0.16_stored_kv_0.15',('direct_kv',.16,.15,0.,.16)))
    conditions.append(('snapshot_state_0.15',('snapshot',0.,.15,0.,0.)))
    conditions.append(('only_KV_state_0.15',('state_value_only',0.,.15,0.,0.)))
    conditions.append(('only_normalizer_0.15',('state_norm_only',0.,.15,0.,0.)))
    for z_rms in (.03,.05,.07,.10):
        normalizer = f'normalizer_{z_rms:.2f}'
        conditions.append((f'KV_0.15_z_{z_rms:.2f}',(normalizer,0.,.15,0.,0.)))
        if z_rms in (.03,.05):
            conditions.append((f'KV_0.15_z_{z_rms:.2f}_read_0.10',(normalizer,0.,.15,0.,.10)))
            conditions.append((f'KV_0.15_z_{z_rms:.2f}_dense_0.10',(normalizer,.10,.15,0.,0.)))
    for refresh in (4,8):
        conditions.append((f'refresh_{refresh}_state_0.15',(f'refresh_{refresh}',0.,.15,0.,0.)))
    output={'corpus':meta,'python':sys.version,'torch':torch.__version__,'steps':args.steps,'train_window':LENGTH,
            'test_window':args.length,'test_windows':len(windows),'test_window_starts_sha256':digest(starts.numpy().tobytes()),
            'model':{'blocks':DEPTH,'width':DIM,'heads':HEADS,'positive_features':FEATURES,
                     'normalization':'y=q^T S/(q^T z), S+=kv^T, z+=k; independently perturbed S,z; no decay; causal true history.'},
            'settings':dict(conditions),'train_batch':32,'runs':[]}
    for seed in args.seeds:
        model=train(tr,seed,args.steps,32)
        output['model']['trainable_parameters']=sum(p.numel() for p in model.parameters())
        rows={}
        ref=None
        for name,setting in conditions:
            metric, raw = evaluate(model,windows,setting,seed+11801,ref)
            if name=='clean':
                ref=raw
            if name=='sequential_control':
                assert (raw-ref).abs().max() < 5e-5
            rows[name]=metric
            print(seed,name,metric['all'],flush=True)
        output['runs'].append({'model_seed':seed,'noise_seed':seed+11801,'metrics':rows})
        args.output.write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
