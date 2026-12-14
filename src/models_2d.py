import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

from src.data import rdkit_descriptors, smiles_to_graph


def fit_ridge(x_tr, y_tr, x_te, feat_ms):
    scaler = StandardScaler()
    model = RidgeCV(alphas=np.logspace(-1, 5, 25))
    model.fit(scaler.fit_transform(x_tr), y_tr)

    t0 = time.perf_counter()
    for _ in range(10):
        pred = model.predict(scaler.transform(x_te))
    infer_ms = 1000.0 * (time.perf_counter() - t0) / (10 * len(x_te))
    return pred, None, feat_ms + infer_ms


def fit_catboost_ensemble(x_tr, y_tr, x_va, y_va, x_te, feat_ms, n_seeds=5, seed=42):
    models = []
    for s in range(n_seeds):
        m = CatBoostRegressor(
            iterations=1200,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=seed + s * 101,
            verbose=False,
        )
        m.fit(x_tr, y_tr, eval_set=(x_va, y_va), early_stopping_rounds=80, verbose=False)
        models.append(m)

    t0 = time.perf_counter()
    for _ in range(5):
        preds = np.stack([m.predict(x_te) for m in models])
    infer_ms = 1000.0 * (time.perf_counter() - t0) / (5 * len(x_te))
    return preds.mean(axis=0), preds.std(axis=0, ddof=1), feat_ms + infer_ms


class GINELayer(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.LayerNorm(dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index, e):
        agg = torch.zeros_like(h)
        if edge_index.numel() > 0:
            agg.index_add_(0, edge_index[1], F.silu(h[edge_index[0]] + e))
        return self.norm(h + self.mlp((1.0 + self.eps) * h + agg))


class MolecularGINE(nn.Module):
    def __init__(self, node_dim, edge_dim, global_dim, dim=128, n_layers=4, dropout=0.15):
        super().__init__()
        self.node_enc = nn.Linear(node_dim, dim)
        self.edge_enc = nn.Linear(edge_dim, dim)
        self.layers = nn.ModuleList([GINELayer(dim, dropout) for _ in range(n_layers)])
        self.glob_enc = nn.Sequential(nn.Linear(global_dim, dim // 2), nn.LayerNorm(dim // 2), nn.SiLU())
        self.head = nn.Sequential(
            nn.Linear(dim * 2 + dim // 2, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )

    def forward(self, x, edge_index, edge_attr, batch_idx, g_feat, batch_size):
        h = self.node_enc(x)
        e = self.edge_enc(edge_attr)
        for layer in self.layers:
            h = layer(h, edge_index, e)
        sum_p = torch.zeros((batch_size, h.size(-1)), device=h.device)
        cnt = torch.zeros((batch_size, 1), device=h.device)
        sum_p.index_add_(0, batch_idx, h)
        cnt.index_add_(0, batch_idx, torch.ones((h.size(0), 1), device=h.device))
        mean_p = sum_p / cnt.clamp(min=1.0)
        return self.head(torch.cat([mean_p, sum_p / 20.0, self.glob_enc(g_feat)], dim=-1)).squeeze(-1)


def _collate(graphs, desc, y=None):
    xs, eis, eas, bidx = [], [], [], []
    offset = 0
    for i, (nx, ei, ea) in enumerate(graphs):
        xs.append(nx)
        bidx.append(np.full(len(nx), i, dtype=np.int64))
        if ei.shape[1] > 0:
            eis.append(ei + offset)
            eas.append(ea)
        offset += len(nx)
    x = torch.from_numpy(np.concatenate(xs))
    bi = torch.from_numpy(np.concatenate(bidx))
    ei = torch.from_numpy(np.concatenate(eis, axis=1)) if eis else torch.zeros((2, 0), dtype=torch.long)
    ea = torch.from_numpy(np.concatenate(eas)) if eas else torch.zeros((0, graphs[0][2].shape[1]), dtype=torch.float32)
    gf = torch.from_numpy(desc.astype(np.float32))
    yt = torch.from_numpy(y.astype(np.float32)) if y is not None else None
    return x, ei, ea, bi, gf, len(graphs), yt


def fit_gnn(tr_smi, y_tr, va_smi, y_va, te_smi, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_g = [smiles_to_graph(s) for s in tr_smi]
    va_g = [smiles_to_graph(s) for s in va_smi]
    t0 = time.perf_counter()
    te_g = [smiles_to_graph(s) for s in te_smi]
    te_d_raw = rdkit_descriptors(te_smi)
    feat_ms = 1000.0 * (time.perf_counter() - t0) / len(te_smi)

    scaler = StandardScaler()
    tr_d = scaler.fit_transform(rdkit_descriptors(tr_smi))
    va_d = scaler.transform(rdkit_descriptors(va_smi))
    te_d = scaler.transform(te_d_raw)

    mu, sd = float(y_tr.mean()), float(y_tr.std()) + 1e-8
    y_norm = (y_tr - mu) / sd

    model = MolecularGINE(tr_g[0][0].shape[1], tr_g[0][2].shape[1], tr_d.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=80)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    def predict(graphs, desc):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(graphs), 64):
                x, ei, ea, bi, gf, bs, _ = _collate(graphs[i : i + 64], desc[i : i + 64])
                out.append(model(x.to(device), ei.to(device), ea.to(device), bi.to(device), gf.to(device), bs).cpu().numpy())
        return np.concatenate(out) * sd + mu

    best_rmse, best_state, stale = float("inf"), copy.deepcopy(model.state_dict()), 0
    rng = np.random.default_rng(seed)

    for _ in range(80):
        model.train()
        order = rng.permutation(len(tr_g))
        for i in range(0, len(order), 32):
            idx = order[i : i + 32]
            x, ei, ea, bi, gf, bs, yb = _collate([tr_g[k] for k in idx], tr_d[idx], y_norm[idx])
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x.to(device), ei.to(device), ea.to(device), bi.to(device), gf.to(device), bs), yb.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        rmse = float(np.sqrt(np.mean((predict(va_g, va_d) - y_va) ** 2)))
        if rmse < best_rmse - 1e-4:
            best_rmse, best_state, stale = rmse, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 15:
                break

    model.load_state_dict(best_state)
    _ = predict(te_g, te_d)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ti = time.perf_counter()
    for _ in range(5):
        pred = predict(te_g, te_d)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = 1000.0 * (time.perf_counter() - ti) / (5 * len(te_smi))
    return pred, None, feat_ms + infer_ms


def fit_chemberta(tr_smi, y_tr, va_smi, y_va, te_smi, seed=42):
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = "DeepChem/ChemBERTa-77M-MTR"

    tok = AutoTokenizer.from_pretrained(name)
    enc = AutoModel.from_pretrained(name)
    hidden = enc.config.hidden_size

    class Regressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = enc
            self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

        def forward(self, ids, mask):
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
            m = mask.unsqueeze(-1).float()
            pooled = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            return self.head(pooled).squeeze(-1)

    model = Regressor().to(device)
    mu, sd = float(y_tr.mean()), float(y_tr.std()) + 1e-8
    y_norm = (y_tr - mu) / sd

    tr_t = tok(list(tr_smi), padding=True, truncation=True, max_length=160, return_tensors="pt")
    va_t = tok(list(va_smi), padding=True, truncation=True, max_length=160, return_tensors="pt")
    t0 = time.perf_counter()
    te_t = tok(list(te_smi), padding=True, truncation=True, max_length=160, return_tensors="pt")
    feat_ms = 1000.0 * (time.perf_counter() - t0) / len(te_smi)

    opt = torch.optim.AdamW(
        [{"params": model.enc.parameters(), "lr": 3e-5}, {"params": model.head.parameters(), "lr": 1e-4}],
        weight_decay=0.01,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=25)
    loss_fn = nn.SmoothL1Loss(beta=0.5)

    def predict(batch_tok):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(batch_tok["input_ids"]), 64):
                ids = batch_tok["input_ids"][i : i + 64].to(device)
                msk = batch_tok["attention_mask"][i : i + 64].to(device)
                out.append(model(ids, msk).cpu().numpy())
        return np.concatenate(out) * sd + mu

    best_rmse, best_state, stale = float("inf"), copy.deepcopy(model.state_dict()), 0
    rng = np.random.default_rng(seed)

    for _ in range(25):
        model.train()
        order = rng.permutation(len(tr_smi))
        for i in range(0, len(order), 32):
            idx = order[i : i + 32]
            ids = tr_t["input_ids"][idx].to(device)
            msk = tr_t["attention_mask"][idx].to(device)
            yb = torch.from_numpy(y_norm[idx].astype(np.float32)).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(ids, msk), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        rmse = float(np.sqrt(np.mean((predict(va_t) - y_va) ** 2)))
        if rmse < best_rmse - 1e-4:
            best_rmse, best_state, stale = rmse, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 6:
                break

    model.load_state_dict(best_state)
    _ = predict(te_t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    ti = time.perf_counter()
    for _ in range(5):
        pred = predict(te_t)
    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_ms = 1000.0 * (time.perf_counter() - ti) / (5 * len(te_smi))
    return pred, None, feat_ms + infer_ms
