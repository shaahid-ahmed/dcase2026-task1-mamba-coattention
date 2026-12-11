"""Reconstructed forward pass for the three blind models (library used by later scripts)."""
import numpy as np, torch
F = torch.nn.functional
D = "/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad/blind_pkg/"

def load(m, dtype=torch.float32):
    return {k: torch.tensor(v).to(dtype) if v.dtype != np.int64 else torch.tensor(v) for k, v in np.load(D + f"model_{m}.npz").items()}

class Net:
    def __init__(self, m, dtype=torch.float32, act=torch.relu):
        self.m = m; self.P = load(m, dtype); self.act = act
        self.two = len(self.P) == 158
        self.rec = None
    def p(self, i): return self.P[f"p{i:03d}"]
    def bn(self, z, gi, mode):
        g, b, rm, rv = self.p(gi), self.p(gi+1), self.p(gi+2), self.p(gi+3)
        if mode == 'train':
            mu = z.mean(0); var = z.var(0, unbiased=False)
            if self.rec is not None: self.rec.append((f"p{gi:03d}", mu, z.var(0, unbiased=True), rm, rv))
            return (z - mu) / torch.sqrt(var + 1e-5) * g + b
        if self.rec is not None: self.rec.append((f"p{gi:03d}", z.mean(0), z.var(0), rm, rv))
        return (z - rm) / torch.sqrt(rv + 1e-5) * g + b
    def branch(self, x, base, mode='eval', drop=0.0, input_bn_mode='eval'):
        a = self.act
        x = self.bn(x, base+48, input_bn_mode) if input_bn_mode == 'train' else (x - self.p(base+50)) / torch.sqrt(self.p(base+51) + 1e-5) * self.p(base+48) + self.p(base+49)
        h = a(x @ self.p(base).T + self.p(base+1))
        for blk in range(3):
            o = base + 2 + 14*blk
            z = a(self.bn(h @ self.p(o).T + self.p(o+1), o+4, mode))
            if drop > 0: z = F.dropout(z, drop, training=True)
            z = self.bn(z @ self.p(o+2).T + self.p(o+3), o+9, mode)
            h = a(h + z)
        z = a(h @ self.p(base+44).T + self.p(base+45))
        z = self.bn(z @ self.p(base+46).T + self.p(base+47), base+53, mode)
        return z  # 128-d branch embedding (post-BN, activation applied by caller if any)
    def head(self, f, mode='eval', drop=0.0):
        a = self.act; o = 120 if self.two else 58
        z = a(f @ self.p(o).T + self.p(o+1))
        z = a(z @ self.p(o+2).T + self.p(o+3))
        h = a(z @ self.p(o+4).T + self.p(o+5))
        for blk in range(2):
            q = o + 6 + 14*blk
            z = a(self.bn(h @ self.p(q).T + self.p(q+1), q+4, mode))
            if drop > 0: z = F.dropout(z, drop, training=True)
            z = self.bn(z @ self.p(q+2).T + self.p(q+3), q+9, mode)
            h = a(h + z)
        q = o + 34
        z = a(h @ self.p(q).T + self.p(q+1))
        return z @ self.p(q+2).T + self.p(q+3)
    def forward(self, xA, xB=None, mode='eval', branch_act=True, gate='softmax', drop=0.0, return_gate=False, input_bn_mode='eval'):
        hA = self.branch(xA, 0, mode, drop, input_bn_mode)
        if branch_act: hA = self.act(hA)
        if not self.two:
            out = self.head(hA, mode, drop); return (out, None) if return_gate else out
        hB = self.branch(xB, 58, mode, drop, input_bn_mode)
        if branch_act: hB = self.act(hB)
        gh = self.act(torch.cat([hA, hB], 1) @ self.p(116).T + self.p(117))
        gl = gh @ self.p(118).T + self.p(119)
        if gate == 'softmax': g = torch.softmax(gl, 1)
        elif gate == 'sigmoid': g = torch.sigmoid(gl)
        elif gate == 'softmax_swapped': g = torch.softmax(gl, 1).flip(1)
        elif gate == 'none': g = torch.ones_like(gl)
        f = g[:, :1] * hA + g[:, 1:] * hB
        out = self.head(f, mode, drop)
        return (out, g) if return_gate else out
