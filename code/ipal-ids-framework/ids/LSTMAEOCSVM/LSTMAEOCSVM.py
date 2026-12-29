import copy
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
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset

    HAS_TORCH = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if DEVICE.type == "cuda":
        # The host driver provides an older cuDNN than this torch build expects.
        # Native CUDA kernels keep the baseline reproducible without a 650 MB wheel.
        torch.backends.cudnn.enabled = False
except ImportError:
    HAS_TORCH = False
    DEVICE = "cpu"

if HAS_TORCH:
    class LSTMAutoencoder(nn.Module):
        def __init__(self, input_dim, hidden_dim=64, latent_dim=32, num_layers=1):
            super().__init__()
            self.encoder = nn.LSTM(
                input_dim, hidden_dim, num_layers=num_layers, batch_first=True
            )
            self.enc_to_latent = nn.Linear(hidden_dim, latent_dim)
            self.latent_to_dec = nn.Linear(latent_dim, hidden_dim)
            self.decoder = nn.LSTM(
                hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True
            )
            self.output = nn.Linear(hidden_dim, input_dim)

        def encode(self, x):
            _, (h, _) = self.encoder(x)
            return self.enc_to_latent(h[-1])

        def decode(self, z, seq_len):
            h = self.latent_to_dec(z).unsqueeze(1).repeat(1, seq_len, 1)
            out, _ = self.decoder(h)
            return self.output(out)

        def forward(self, x):
            z = self.encode(x)
            return self.decode(z, x.size(1)), z


class LSTMAEOCSVM(MetaIDS):
    _name = "LSTMAEOCSVM"
    _description = "LSTM Autoencoder with One-Class SVM (2025 baseline)"
    _requires = ["train.state", "live.state"]

    _LSTMAEOCSVM_default_settings = {
        "ignore": [],
        "window_size": 30,
        "hidden_dim": 64,
        "latent_dim": 32,
        "epochs": 20,
        "batch_size": 256,
        "lr": 0.001,
        "nu": 0.05,
        "gamma": 0.1,
        "subsample": 10000,
        "threshold_quantile": 0.995,
        "seed": 1,
        "cpus": 1,
    }
    _supports_preprocessor = False

    def __init__(self, name=None):
        super().__init__(name=name)
        self._add_default_settings(self._LSTMAEOCSVM_default_settings)
        self.sensor_order = []
        self.mins = None
        self.ranges = None
        self.model = None
        self.infer_device = DEVICE
        self.scaler = None
        self.svm = None
        self.threshold = None
        self.buffer = deque(maxlen=int(self.settings["window_size"]))
        self.stats = {"total_steps": 0, "train_seconds": 0.0, "infer_seconds": 0.0}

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
            rows = [json.loads(line)["state"] for line in f if line.strip()]
        return rows

    def train(self, ipal=None, state=None):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for LSTMAEOCSVM")
        seed = self._seed_everything()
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
        starts = np.arange(0, len(Xn) - W + 1)
        if len(starts) == 0:
            raise RuntimeError("Training data shorter than window")
        # subsample windows for AE training if the training set is very large
        max_ae_windows = int(self.settings.get("ae_subsample", 60000))
        if len(starts) > max_ae_windows:
            idx = np.linspace(0, len(starts) - 1, max_ae_windows).astype(int)
            starts_ae = starts[idx]
        else:
            starts_ae = starts
        windows = np.stack([Xn[i : i + W] for i in starts_ae]).astype(np.float32)

        batch_size = int(self.settings["batch_size"])
        dataset = TensorDataset(torch.from_numpy(windows))
        dl = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        model = LSTMAutoencoder(
            input_dim=len(self.sensor_order),
            hidden_dim=int(self.settings["hidden_dim"]),
            latent_dim=int(self.settings["latent_dim"]),
        ).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=float(self.settings["lr"]))
        loss_fn = nn.MSELoss()
        model.train()
        for epoch in range(int(self.settings["epochs"])):
            for (batch,) in dl:
                batch = batch.to(DEVICE)
                opt.zero_grad()
                out, _ = model(batch)
                loss = loss_fn(out, batch)
                loss.backward()
                opt.step()
        model.eval()
        self.model = model

        # latent representations for OCSVM
        sub_n = min(int(self.settings["subsample"]), len(starts))
        idx = np.linspace(0, len(starts) - 1, sub_n).astype(int) if len(starts) > sub_n else np.arange(len(starts))
        latents = []
        with torch.no_grad():
            for i in idx:
                w = torch.from_numpy(Xn[i : i + W][None, :, :]).to(DEVICE)
                latents.append(model.encode(w).cpu().numpy()[0])
        latents = np.stack(latents).astype(np.float64)
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import OneClassSVM

        self.scaler = StandardScaler().fit(latents)
        lat = self.scaler.transform(latents)
        self.svm = OneClassSVM(
            kernel="rbf", nu=float(self.settings["nu"]), gamma=float(self.settings["gamma"])
        )
        self.svm.fit(lat)
        # threshold from training score distribution
        scores = -self.svm.decision_function(lat)
        self.threshold = float(np.quantile(scores, float(self.settings["threshold_quantile"])))
        self.stats["train_seconds"] = time.time() - t0
        settings.logger.info(
            f"[{self._name}] trained on {len(windows)} windows, threshold={self.threshold:.6f}"
        )
        self.save_trained_model()

    def _score_window(self):
        if len(self.buffer) < int(self.settings["window_size"]):
            return None
        x = np.stack(list(self.buffer))[None, :, :].astype(np.float32)
        with torch.no_grad():
            z = self.model.encode(torch.from_numpy(x).to(self.infer_device)).cpu().numpy().astype(np.float64)
        z = self.scaler.transform(z)
        return float(-self.svm.decision_function(z)[0])

    def new_state_msg(self, msg):
        t0 = time.time()
        state = msg["state"]
        if self.model is None:
            self.load_trained_model()
        vec = np.array([state.get(s, 0.0) for s in self.sensor_order], dtype=np.float32)
        vec = (vec - self.mins) / self.ranges
        self.buffer.append(vec.tolist())
        score = self._score_window()
        alert = bool(score is not None and score > self.threshold)
        self.stats["total_steps"] += 1
        self.stats["infer_seconds"] += time.time() - t0
        return alert, (score if score is not None else 0.0)

    def save_trained_model(self, incomplete=False):
        path = self._resolve_model_file_path()
        obj = {
            "settings": self.settings,
            "sensor_order": self.sensor_order,
            "mins": self.mins,
            "ranges": self.ranges,
            "threshold": self.threshold,
            "state_dict": self.model.state_dict() if self.model is not None else None,
            "scaler": self.scaler,
            "svm": self.svm,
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
        self.threshold = obj["threshold"]
        self.scaler = obj["scaler"]
        self.svm = obj["svm"]
        self.model = LSTMAutoencoder(
            input_dim=len(self.sensor_order),
            hidden_dim=int(obj["settings"]["hidden_dim"]),
            latent_dim=int(obj["settings"]["latent_dim"]),
        ).to(self.infer_device)
        self.model.load_state_dict(obj["state_dict"])
        self.model.eval()
        return True

    def visualize_model(self):
        return None, None
