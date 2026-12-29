import json
import os
import random
import re
import time
from collections import deque

import joblib
import numpy as np

import ipal_iids.settings as settings
from ids.ids import MetaIDS

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    HAS_TORCH = False
    DEVICE = "cpu"


def _group_swat(name):
    m = re.search(r"(\d{3})", name)
    if m:
        num = int(m.group(1))
        return f"P{num // 100}"
    return "other"


def _group_hai(name):
    if "_" in name:
        return name.split("_")[0]
    return "other"


def _group_batadal(name):
    if name.startswith("L_T"):
        return "tank"
    if name.startswith("F_PU") or name.startswith("S_PU"):
        return "pump"
    if name.startswith("F_PRV"):
        return "prv"
    if name.startswith("F_V") or name.startswith("S_V"):
        return "valve"
    return "other"


def make_groups(names, dataset):
    if dataset.upper() == "SWAT":
        fn = _group_swat
    elif dataset.upper() == "HAI":
        fn = _group_hai
    elif dataset.upper() == "BATADAL":
        fn = _group_batadal
    else:
        fn = lambda n: "all"
    groups = {}
    for i, n in enumerate(names):
        groups.setdefault(fn(n), []).append(i)
    return [sorted(v) for _, v in sorted(groups.items()) if v]


if HAS_TORCH:
    class DenseGAT(nn.Module):
        def __init__(self, dim, dropout=0.1):
            super().__init__()
            self.lin = nn.Linear(dim, dim)
            self.att = nn.Parameter(torch.randn(1, 2 * dim) * 0.1)
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(dim, dim)

        def forward(self, x, mask=None):
            # x: (B, M, D)
            h = self.lin(x)
            e = (h * self.att[..., : x.size(-1)]).sum(-1, keepdim=True) + (
                h * self.att[..., x.size(-1) :]
            ).sum(-1, keepdim=True).transpose(1, 2)
            e = F.leaky_relu(e, 0.2)
            if mask is not None:
                pair = mask[:, :, None] & mask[:, None, :]
                e = e.masked_fill(~pair, -1e9)
            alpha = torch.softmax(e, dim=-1)
            alpha = self.drop(alpha)
            return self.out(alpha @ h)


class PCGATModel(nn.Module):
    def __init__(self, node_num, process_groups, controller_groups, window, dim=32):
        super().__init__()
        self.node_num = node_num
        self.process_groups = process_groups
        self.controller_groups = controller_groups
        self.window = window
        self.dim = dim
        self.conv = nn.Conv1d(1, dim, kernel_size=min(5, window), padding=min(5, window) // 2)
        conv_out = window + 2 * (min(5, window) // 2) - min(5, window) + 1
        self.enc_lin = nn.Linear(dim * conv_out, dim)
        self.proc_gat = DenseGAT(dim)
        self.proc_high = DenseGAT(dim)
        self.ctrl_gat = DenseGAT(dim)
        self.ctrl_high = DenseGAT(dim)
        self.pred = nn.Sequential(
            nn.Linear(3 * dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, 1),
        )

    def _grp_embed(self, x, groups, gat, high):
        # x: (B, N, D)
        outs = []
        for idx in groups:
            g = x[:, idx, :]
            mask = torch.ones(g.size(0), g.size(1), dtype=torch.bool, device=x.device)
            h = gat(g, mask)
            outs.append(h.mean(dim=1))
        if len(outs) == 1:
            return x + outs[0].unsqueeze(1)
        ge = torch.stack(outs, dim=1)
        mask = torch.ones(ge.size(0), ge.size(1), dtype=torch.bool, device=x.device)
        gh = high(ge, mask)
        # broadcast group embedding to nodes
        full = torch.zeros_like(x)
        for j, idx in enumerate(groups):
            full[:, idx, :] = gh[:, j : j + 1, :]
        return x + full

    def forward(self, win):
        # win: (B, W, N)
        B, W, N = win.shape
        x = win.permute(0, 2, 1).reshape(B * N, 1, W)
        h = F.relu(self.conv(x))
        h = h.reshape(B * N, -1)
        h = F.relu(self.enc_lin(h))
        node = h.reshape(B, N, self.dim)
        proc = self._grp_embed(node, self.process_groups, self.proc_gat, self.proc_high)
        ctrl = self._grp_embed(node, self.controller_groups, self.ctrl_gat, self.ctrl_high)
        feat = torch.cat([node, proc, ctrl], dim=-1)
        return self.pred(feat).squeeze(-1)  # (B, N)


class PCGAT(MetaIDS):
    _name = "PCGAT"
    _description = "Process and Controller Graph Attention Network (Actuators 2025)"
    _requires = ["train.state", "live.state"]

    _PCGAT_default_settings = {
        "ignore": [],
        "dataset_name": "SWaT",
        "window_size": 5,
        "embed_dim": 32,
        "epochs": 30,
        "batch_size": 128,
        "lr": 0.005,
        "max_train_windows": 120000,
        "threshold_quantile": 0.995,
        "seed": 1,
        "cpus": 1,
    }
    _supports_preprocessor = False

    def __init__(self, name=None):
        super().__init__(name=name)
        self._add_default_settings(self._PCGAT_default_settings)
        self.sensor_order = []
        self.mins = None
        self.ranges = None
        self.model = None
        self.infer_device = DEVICE
        self.process_groups = None
        self.controller_groups = None
        self.err_median = None
        self.err_iqr = None
        self.threshold = None
        self.history = deque(maxlen=int(self.settings["window_size"]))
        self.stats = {"total_steps": 0, "train_seconds": 0.0}

    def _seed_everything(self):
        seed = int(self.settings.get("seed", 0) or 0)
        if seed <= 0:
            return seed
        random.seed(seed)
        np.random.seed(seed)
        if HAS_TORCH:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        return seed

    def _read_states(self, path):
        with self._open_file(path) as f:
            return [json.loads(line)["state"] for line in f if line.strip()]

    def train(self, ipal=None, state=None):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for PCGAT")
        self._seed_everything()
        t0 = time.time()
        rows = self._read_states(state)
        ignore = set(self.settings.get("ignore", []))
        self.sensor_order = [s for s in rows[0] if s not in ignore]
        X = np.array([[r.get(s, 0.0) for s in self.sensor_order] for r in rows], dtype=np.float32)
        self.mins = X.min(axis=0)
        self.ranges = X.max(axis=0) - self.mins
        self.ranges[self.ranges == 0] = 1.0
        Xn = (X - self.mins) / self.ranges
        W = int(self.settings["window_size"])
        starts = np.arange(0, len(Xn) - W)
        if len(starts) == 0:
            raise RuntimeError("Training data too short")
        sub = int(self.settings.get("max_train_windows", 120000))
        if len(starts) > sub:
            starts = starts[np.linspace(0, len(starts) - 1, sub).astype(int)]
        # build windows and next-step targets
        wins = np.stack([Xn[i : i + W] for i in starts]).astype(np.float32)
        ys = Xn[starts + W].astype(np.float32)
        self.process_groups = make_groups(self.sensor_order, str(self.settings.get("dataset_name", "SWaT")))
        self.controller_groups = self.process_groups
        model = PCGATModel(
            len(self.sensor_order), self.process_groups, self.controller_groups, W,
            dim=int(self.settings["embed_dim"]),
        ).to(DEVICE)
        ds = TensorDataset(torch.from_numpy(wins), torch.from_numpy(ys))
        dl = DataLoader(ds, batch_size=int(self.settings["batch_size"]), shuffle=True)
        opt = optim.Adam(model.parameters(), lr=float(self.settings["lr"]))
        loss_fn = nn.MSELoss()
        model.train()
        for _ in range(int(self.settings["epochs"])):
            for bx, by in dl:
                bx = bx.to(DEVICE)
                by = by.to(DEVICE)
                opt.zero_grad()
                pred = model(bx)
                loss = loss_fn(pred, by)
                loss.backward()
                opt.step()
        model.eval()
        self.model = model
        # per-sensor error distribution on a subset of training windows
        n_eval = min(20000, len(wins))
        sel = np.linspace(0, len(wins) - 1, n_eval).astype(int) if len(wins) > n_eval else np.arange(len(wins))
        errs = []
        with torch.no_grad():
            for i in sel:
                bx = torch.from_numpy(wins[i : i + 1]).to(DEVICE)
                pred = model(bx)
                errs.append(np.abs(pred.cpu().numpy()[0] - ys[i]))
        errs = np.stack(errs)
        self.err_median = np.median(errs, axis=0)
        q1 = np.quantile(errs, 0.25, axis=0)
        q3 = np.quantile(errs, 0.75, axis=0)
        self.err_iqr = q3 - q1
        self.err_iqr[self.err_iqr == 0] = 1e-6
        scores = np.max((errs - self.err_median) / self.err_iqr, axis=1)
        self.threshold = float(np.quantile(scores, float(self.settings["threshold_quantile"])))
        self.stats["train_seconds"] = time.time() - t0
        settings.logger.info(f"[{self._name}] trained in {self.stats['train_seconds']:.1f}s threshold={self.threshold:.4f}")
        self.save_trained_model()

    def _score_current(self, current_norm):
        if len(self.history) < int(self.settings["window_size"]):
            return None
        win = np.stack(list(self.history))[None, :, :].astype(np.float32)
        with torch.no_grad():
            pred = self.model(torch.from_numpy(win).to(self.infer_device)).cpu().numpy()[0]
        err = np.abs(pred - current_norm)
        score = float(np.max((err - self.err_median) / self.err_iqr))
        return score

    def new_state_msg(self, msg):
        if self.model is None:
            self.load_trained_model()
        state = msg["state"]
        current = np.array([state.get(s, 0.0) for s in self.sensor_order], dtype=np.float32)
        current = (current - self.mins) / self.ranges
        score = self._score_current(current)
        self.history.append(current.tolist())
        self.stats["total_steps"] += 1
        return bool(score is not None and score > self.threshold), (score if score is not None else 0.0)

    def save_trained_model(self, incomplete=False):
        path = self._resolve_model_file_path()
        obj = {
            "settings": self.settings,
            "sensor_order": self.sensor_order,
            "mins": self.mins,
            "ranges": self.ranges,
            "process_groups": self.process_groups,
            "controller_groups": self.controller_groups,
            "err_median": self.err_median,
            "err_iqr": self.err_iqr,
            "threshold": self.threshold,
            "state_dict": self.model.state_dict() if self.model is not None else None,
        }
        joblib.dump(obj, str(path))
        return True

    def load_trained_model(self):
        if HAS_TORCH:
            torch.set_num_threads(1)
        path = self._resolve_model_file_path()
        if not os.path.exists(path):
            return False
        obj = joblib.load(str(path))
        self.infer_device = torch.device("cpu")
        self.sensor_order = obj["sensor_order"]
        self.mins = obj["mins"]
        self.ranges = obj["ranges"]
        self.process_groups = obj["process_groups"]
        self.controller_groups = obj["controller_groups"]
        self.err_median = obj["err_median"]
        self.err_iqr = obj["err_iqr"]
        self.threshold = obj["threshold"]
        self.model = PCGATModel(
            len(self.sensor_order), self.process_groups, self.controller_groups,
            int(obj["settings"]["window_size"]), dim=int(obj["settings"]["embed_dim"]),
        ).to(self.infer_device)
        self.model.load_state_dict(obj["state_dict"])
        self.model.eval()
        return True

    def visualize_model(self):
        return None, None
