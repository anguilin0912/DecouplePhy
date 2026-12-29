import json
import os
import random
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
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except ImportError:
    HAS_TORCH = False
    DEVICE = "cpu"


class GDN(nn.Module):
    def __init__(self, node_num, window, dim=64, topk=5):
        super().__init__()
        self.node_num = node_num
        self.window = window
        self.dim = dim
        self.topk = topk
        self.embedding = nn.Embedding(node_num, dim)
        self.lin = nn.Linear(window, dim)
        self.att_i = nn.Parameter(torch.randn(1, 2 * dim) * 0.1)
        self.att_j = nn.Parameter(torch.randn(1, 2 * dim) * 0.1)
        self.bn = nn.BatchNorm1d(dim)
        self.out = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, 1),
        )
        nn.init.kaiming_uniform_(self.embedding.weight, a=np.sqrt(5))

    def forward(self, x):
        # x: (B, N, W)
        B, N, W = x.shape
        h = F.relu(self.lin(x))  # (B,N,dim)
        emb = self.embedding.weight  # (N,dim)
        # cosine similarity graph
        w = emb.norm(dim=-1, keepdim=True)
        cos = emb @ emb.t() / (w @ w.t() + 1e-8)
        topk_idx = torch.topk(cos, self.topk, dim=-1).indices  # (N,K)
        adj = torch.zeros(N, N, device=x.device, dtype=torch.bool)
        rows = torch.arange(N, device=x.device).unsqueeze(1).repeat(1, self.topk)
        adj[rows, topk_idx] = True
        adj = adj | torch.eye(N, device=x.device, dtype=torch.bool)
        # attention with node features and embeddings
        h_i = h
        e_i = emb.unsqueeze(0).expand(B, N, self.dim)
        key = torch.cat([h_i, e_i], dim=-1)
        ai = (key * self.att_i).sum(-1, keepdim=True)  # (B,N,1)
        aj = (key * self.att_j).sum(-1, keepdim=True)  # (B,N,1)
        score = F.leaky_relu(ai + aj.transpose(1, 2), 0.2)  # (B,N,N)
        score = score.masked_fill(~adj.unsqueeze(0), -1e9)
        alpha = torch.softmax(score, dim=-1)
        out = torch.einsum('bij,bjd->bid', alpha, h)
        out = out * emb.unsqueeze(0)
        out = self.bn(out.permute(0, 2, 1)).permute(0, 2, 1)
        out = F.relu(out)
        return self.out(out).squeeze(-1)  # (B,N)


class GDNMeta(MetaIDS):
    _name = "GDN"
    _description = "Graph Deviation Network (AAAI 2021) baseline"
    _requires = ["train.state", "live.state"]

    _GDN_default_settings = {
        "ignore": [],
        "window_size": 5,
        "dim": 64,
        "topk": 5,
        "epochs": 30,
        "batch_size": 64,
        "lr": 0.001,
        "max_train_windows": 120000,
        "threshold_quantile": 0.995,
        "seed": 1,
        "cpus": 1,
    }
    _supports_preprocessor = False

    def __init__(self, name=None):
        super().__init__(name=name)
        self._add_default_settings(self._GDN_default_settings)
        self.sensor_order = []
        self.mins = None
        self.ranges = None
        self.model = None
        self.infer_device = DEVICE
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
            raise RuntimeError("PyTorch is required for GDN")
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
        wins = np.stack([Xn[i : i + W] for i in starts]).astype(np.float32)
        wins = np.transpose(wins, (0, 2, 1))  # (M, N, W)
        ys = Xn[starts + W].astype(np.float32)
        model = GDN(
            len(self.sensor_order), W,
            dim=int(self.settings["dim"]),
            topk=int(self.settings["topk"]),
        ).to(DEVICE)
        ds = TensorDataset(torch.from_numpy(wins), torch.from_numpy(ys))
        dl = DataLoader(ds, batch_size=int(self.settings["batch_size"]), shuffle=True)
        opt = torch.optim.Adam(model.parameters(), lr=float(self.settings["lr"]))
        loss_fn = nn.MSELoss()
        model.train()
        for _ in range(int(self.settings["epochs"])):
            for bx, by in dl:
                bx = bx.to(DEVICE)
                by = by.to(DEVICE)
                opt.zero_grad()
                loss = loss_fn(model(bx), by)
                loss.backward()
                opt.step()
        model.eval()
        self.model = model
        n_eval = min(20000, len(wins))
        sel = np.linspace(0, len(wins) - 1, n_eval).astype(int) if len(wins) > n_eval else np.arange(len(wins))
        errs = []
        with torch.no_grad():
            for i in sel:
                pred = model(torch.from_numpy(wins[i : i + 1]).to(DEVICE)).cpu().numpy()[0]
                errs.append(np.abs(pred - ys[i]))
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
        win = np.transpose(win, (0, 2, 1))  # (1, N, W)
        with torch.no_grad():
            pred = self.model(torch.from_numpy(win).to(self.infer_device)).cpu().numpy()[0]
        err = np.abs(pred - current_norm)
        return float(np.max((err - self.err_median) / self.err_iqr))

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
        self.err_median = obj["err_median"]
        self.err_iqr = obj["err_iqr"]
        self.threshold = obj["threshold"]
        self.model = GDN(
            len(self.sensor_order), int(obj["settings"]["window_size"]),
            dim=int(obj["settings"]["dim"]), topk=int(obj["settings"]["topk"]),
        ).to(self.infer_device)
        self.model.load_state_dict(obj["state_dict"])
        self.model.eval()
        return True

    def visualize_model(self):
        return None, None
