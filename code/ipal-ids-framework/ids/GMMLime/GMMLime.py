import json
import os
import time

import joblib
import numpy as np

import ipal_iids.settings as settings
from ids.ids import MetaIDS

try:
    from sklearn.mixture import GaussianMixture
    from scipy.special import logsumexp
except ImportError:
    GaussianMixture = None
    logsumexp = None


class GMMLime(MetaIDS):
    """Gaussian-mixture anomaly detector adapted from Ahmed (ICHCAI 2026).

    The original method uses a Random-Forest RFE step to select 15 sensors and
    then fits a Gaussian mixture only on normal data.  For datasets without
    labelled attack samples in training we replace the supervised RFE with
    variance-based top-k feature selection and keep the normal-only GMM.
    """

    _name = "GMMLime"
    _description = "GMM-Lime anomaly detection (ICHCAI 2026, adapted)"
    _requires = ["train.state", "live.state"]

    _GMMLime_default_settings = {
        "ignore": [],
        "top_k": 15,
        "n_components": 10,
        "threshold_quantile": 0.99,
        "max_fit_samples": 20000,
        "seed": 1,
        "cpus": 1,
    }
    _supports_preprocessor = False

    def __init__(self, name=None):
        super().__init__(name=name)
        self._add_default_settings(self._GMMLime_default_settings)
        self.sensor_order = []
        self.sel_idx = None
        self.mean = None
        self.std = None
        self.weights = None
        self.means = None
        self.covs = None
        self.log_norm = None
        self.threshold = None
        self.stats = {"total_steps": 0, "train_seconds": 0.0}

    def _read_states(self, path):
        with self._open_file(path) as f:
            return [json.loads(line)["state"] for line in f if line.strip()]

    def _scores(self, Xn):
        # Xn: (N, D) selected normalized features
        # diagonal GMM negative log-likelihood
        diff = Xn[:, None, :] - self.means[None, :, :]
        ll = np.log(self.weights)[None, :] + self.log_norm[None, :] - 0.5 * np.sum(
            diff * diff / self.covs[None, :, :], axis=-1
        )
        return -logsumexp(ll, axis=1)

    def train(self, ipal=None, state=None):
        if GaussianMixture is None:
            raise RuntimeError("scikit-learn/scipy required for GMMLime")
        t0 = time.time()
        rows = self._read_states(state)
        ignore = set(self.settings.get("ignore", []))
        self.sensor_order = [s for s in rows[0] if s not in ignore]
        X = np.array([[r.get(s, 0.0) for s in self.sensor_order] for r in rows], dtype=np.float64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1.0
        Xn = (X - self.mean) / self.std
        top_k = int(self.settings.get("top_k", 0))
        if 0 < top_k < Xn.shape[1]:
            self.sel_idx = np.argsort(X.std(axis=0))[::-1][:top_k]
        else:
            self.sel_idx = np.arange(Xn.shape[1])
        Xs_all = Xn[:, self.sel_idx]
        rng = np.random.default_rng(int(self.settings.get("seed", 1)))
        n_fit = min(int(self.settings.get("max_fit_samples", 20000)), len(Xs_all))
        idx = rng.choice(len(Xs_all), size=n_fit, replace=False)
        Xs = Xs_all[idx]
        g = GaussianMixture(
            n_components=int(self.settings["n_components"]),
            covariance_type="diag",
            random_state=int(self.settings.get("seed", 1)),
            reg_covar=1e-4,
        ).fit(Xs)
        self.weights = g.weights_
        self.means = g.means_
        self.covs = g.covariances_
        self.log_norm = -0.5 * np.sum(np.log(2 * np.pi * self.covs), axis=1)
        scores = self._scores(Xs)
        self.threshold = float(np.quantile(scores, float(self.settings["threshold_quantile"])))
        self.stats["train_seconds"] = time.time() - t0
        settings.logger.info(f"[{self._name}] trained in {self.stats['train_seconds']:.1f}s threshold={self.threshold:.4f}")
        self.save_trained_model()

    def new_state_msg(self, msg):
        if self.means is None:
            self.load_trained_model()
        state = msg["state"]
        current = np.array([state.get(s, 0.0) for s in self.sensor_order], dtype=np.float64)
        x = (current - self.mean) / self.std
        xs = x[self.sel_idx][None, :]
        score = float(self._scores(xs)[0])
        self.stats["total_steps"] += 1
        return bool(score > self.threshold), score

    def save_trained_model(self, incomplete=False):
        path = self._resolve_model_file_path()
        joblib.dump({
            "settings": self.settings,
            "sensor_order": self.sensor_order,
            "sel_idx": self.sel_idx,
            "mean": self.mean,
            "std": self.std,
            "weights": self.weights,
            "means": self.means,
            "covs": self.covs,
            "log_norm": self.log_norm,
            "threshold": self.threshold,
        }, str(path))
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
        self.sel_idx = obj["sel_idx"]
        self.mean = obj["mean"]
        self.std = obj["std"]
        self.weights = obj["weights"]
        self.means = obj["means"]
        self.covs = obj["covs"]
        self.log_norm = obj["log_norm"]
        self.threshold = obj["threshold"]
        return True

    def visualize_model(self):
        return None, None
