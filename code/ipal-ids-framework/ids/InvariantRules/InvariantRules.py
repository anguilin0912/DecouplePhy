import json
import os
import time

import joblib
import numpy as np

import ipal_iids.settings as settings
from ids.ids import MetaIDS

try:
    from sklearn.linear_model import Ridge
except ImportError:
    Ridge = None


class InvariantRules(MetaIDS):
    """Data-driven partial-process-invariant rules, adapted from the
    Invariant Rules paradigm (NaNA 2025) for datasets without a full
    expert rule set.

    For each sensor, a linear process invariant is fitted on normal data
    from the remaining sensors.  A test state violates the invariant when
    its standardized residual exceeds a threshold calibrated on a held-out
    normal validation split.  An alarm is raised when at least
    `min_violations` invariants are violated at the same timestep.
    """

    _name = "InvariantRules"
    _description = "Data-driven partial process invariants (adapted Invariant Rules, 2025)"
    _requires = ["train.state", "live.state"]

    _InvariantRules_default_settings = {
        "ignore": [],
        "alpha": 1.0,
        "fit_samples": 20000,
        "threshold_quantile": 0.999,
        "min_violations": 5,
        "seed": 1,
        "cpus": 1,
    }
    _supports_preprocessor = False

    def __init__(self, name=None):
        super().__init__(name=name)
        self._add_default_settings(self._InvariantRules_default_settings)
        self.sensor_order = []
        self.mean = None
        self.std = None
        self.A = None
        self.b = None
        self.thresholds = None
        self.stats = {"total_steps": 0, "train_seconds": 0.0}

    def _read_states(self, path):
        with self._open_file(path) as f:
            return [json.loads(line)["state"] for line in f if line.strip()]

    def train(self, ipal=None, state=None):
        if Ridge is None:
            raise RuntimeError("scikit-learn is required for InvariantRules")
        t0 = time.time()
        rows = self._read_states(state)
        ignore = set(self.settings.get("ignore", []))
        self.sensor_order = [s for s in rows[0] if s not in ignore]
        X = np.array([[r.get(s, 0.0) for s in self.sensor_order] for r in rows], dtype=np.float64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1.0
        Xn = (X - self.mean) / self.std
        n = len(self.sensor_order)
        split = int(0.8 * len(Xn))
        Xtr, Xval = Xn[:split], Xn[split:]
        idx = np.linspace(0, len(Xtr) - 1, min(int(self.settings["fit_samples"]), len(Xtr))).astype(int)
        Xs = Xtr[idx]
        A = np.zeros((n, n), dtype=np.float64)
        b = np.zeros(n, dtype=np.float64)
        alpha = float(self.settings["alpha"])
        for j in range(n):
            others = [k for k in range(n) if k != j]
            m = Ridge(alpha=alpha).fit(Xs[:, others], Xs[:, j])
            A[j, others] = m.coef_
            b[j] = m.intercept_
        # residual on held-out normal validation split
        Rval = Xval - (Xval @ A.T + b)
        self.A = A
        self.b = b
        self.thresholds = np.quantile(np.abs(Rval), float(self.settings["threshold_quantile"]), axis=0)
        self.thresholds[self.thresholds == 0] = 1e-9
        self.stats["train_seconds"] = time.time() - t0
        settings.logger.info(
            f"[{self._name}] trained in {self.stats['train_seconds']:.1f}s "
            f"thresholds median={float(np.median(self.thresholds)):.4f}"
        )
        self.save_trained_model()

    def new_state_msg(self, msg):
        if self.A is None:
            self.load_trained_model()
        state = msg["state"]
        current = np.array([state.get(s, 0.0) for s in self.sensor_order], dtype=np.float64)
        current = (current - self.mean) / self.std
        residual = current - (self.A @ current + self.b)
        count = int(np.sum(np.abs(residual) > self.thresholds))
        self.stats["total_steps"] += 1
        alert = count >= int(self.settings["min_violations"])
        return bool(alert), float(count)

    def save_trained_model(self, incomplete=False):
        path = self._resolve_model_file_path()
        obj = {
            "settings": self.settings,
            "sensor_order": self.sensor_order,
            "mean": self.mean,
            "std": self.std,
            "A": self.A,
            "b": self.b,
            "thresholds": self.thresholds,
        }
        joblib.dump(obj, str(path))
        return True

    def load_trained_model(self):
        path = self._resolve_model_file_path()
        if not os.path.exists(path):
            return False
        try:
            obj = joblib.load(str(path))
        except Exception:
            return False
        self.sensor_order = obj["sensor_order"]
        self.mean = obj["mean"]
        self.std = obj["std"]
        self.A = obj["A"]
        self.b = obj["b"]
        self.thresholds = obj["thresholds"]
        return True

    def visualize_model(self):
        return None, None
