"""
Validation-Weighted Ensemble Model.
Combines probabilities from Optimized Transformer, BiLSTM, Temporal CNN, and XGBoost.
Ensemble weights are optimized strictly using validation set TSS / ROC-AUC.
"""

import json
import logging
import os
from typing import Dict, List, Optional
import numpy as np
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class SolarEnsembleForecaster:
    """
    Validation-weighted soft-voting ensemble of deep neural models and gradient boosting.
    """

    def __init__(
        self,
        models: Optional[Dict[str, any]] = None,
        weights: Optional[Dict[str, float]] = None,
    ):
        self.models = models or {}
        self.weights = weights or {}

    def fit_weights(
        self,
        val_probs_dict: Dict[str, np.ndarray],
        y_val: np.ndarray,
        metric: str = "roc_auc",
    ) -> Dict[str, float]:
        """
        Learns optimal ensemble weights strictly on the validation set.
        """
        from scipy.optimize import minimize
        from sklearn.metrics import roc_auc_score

        model_names = list(val_probs_dict.keys())
        prob_matrix = np.column_stack([val_probs_dict[name] for name in model_names])  # (N, M)
        y_val = np.asarray(y_val, dtype=float).ravel()

        def loss_fn(w):
            w = np.clip(w, 0.0, 1.0)
            if w.sum() > 0:
                w = w / w.sum()
            ens_prob = np.dot(prob_matrix, w)
            # Minimize negative ROC-AUC or Brier loss
            if metric == "roc_auc":
                try:
                    return -roc_auc_score(y_val, ens_prob)
                except Exception:
                    return np.mean((ens_prob - y_val) ** 2)
            else:
                return np.mean((ens_prob - y_val) ** 2)

        init_w = np.ones(len(model_names)) / len(model_names)
        bounds = [(0.0, 1.0) for _ in model_names]
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

        res = minimize(loss_fn, init_w, bounds=bounds, constraints=constraints, method="SLSQP")
        opt_w = np.clip(res.x, 0.0, 1.0)
        opt_w = opt_w / (opt_w.sum() + 1e-8)

        self.weights = {name: float(opt_w[i]) for i, name in enumerate(model_names)}
        logger.info("Fitted validation ensemble weights: %s", self.weights)
        return self.weights

    def predict_proba(self, X_seq: np.ndarray, device: str = "cpu") -> np.ndarray:
        """
        Generates ensemble probability predictions.
        """
        preds = []
        weights = []

        for name, model in self.models.items():
            w = self.weights.get(name, 1.0 / len(self.models))
            if w <= 0.001:
                continue

            if isinstance(model, nn.Module):
                model.eval()
                model.to(device)
                with torch.no_grad():
                    tensor_x = torch.tensor(X_seq, dtype=torch.float32).to(device)
                    # Batch processing if large
                    if len(tensor_x) > 512:
                        batch_probs = []
                        for start in range(0, len(tensor_x), 512):
                            batch = tensor_x[start : start + 512]
                            p = model(batch).cpu().numpy().ravel()
                            batch_probs.append(p)
                        prob = np.concatenate(batch_probs)
                    else:
                        prob = model(tensor_x).cpu().numpy().ravel()
            elif hasattr(model, "predict_proba"):
                prob = model.predict_proba(X_seq).ravel()
            else:
                raise TypeError(f"Unknown model type for {name}: {type(model)}")

            preds.append(prob)
            weights.append(w)

        if not preds:
            raise RuntimeError("No active models in ensemble.")

        preds_mat = np.column_stack(preds)  # (N, M)
        norm_weights = np.array(weights) / sum(weights)
        ens_prob = np.dot(preds_mat, norm_weights)
        return ens_prob.astype(np.float32)

    def save_weights(self, output_path: str = "checkpoints/ensemble_weights.json") -> None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(self.weights, f, indent=2)
        logger.info("Saved ensemble weights to %s", output_path)
