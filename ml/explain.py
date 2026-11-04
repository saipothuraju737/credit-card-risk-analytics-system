"""Model explanations: SHAP (tree / linear models) aggregated back to the raw input features.

Explanations describe how the FITTED MODEL arrived at its score. They show association
learned from historical data, NOT causes of default.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import FEATURES, original_feature_name


class Explainer:
    def __init__(self, pipeline):
        import shap  # local import: keeps the app importable even if shap is missing
        self.pipeline = pipeline
        self.pre = pipeline[:-1]
        self.model = pipeline[-1]
        self.names = [original_feature_name(n) for n in self.pre.get_feature_names_out()]
        if hasattr(self.model, "feature_importances_"):
            self._ex = shap.TreeExplainer(self.model)
            self.kind = "tree"
        elif hasattr(self.model, "coef_"):
            self.kind = "linear"
            self._ex = None
        else:
            raise ValueError("Unsupported model type for explanations")
        self.units = "probability" if type(self.model).__name__ in ("RandomForestClassifier", "DecisionTreeClassifier") else "log-odds"
        self.method = "SHAP (TreeExplainer)" if self.kind == "tree" else "Linear contributions (coefficient x standardised value)"

    def contributions(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        """Per-row contribution of each ORIGINAL feature (one-hot columns are summed)."""
        Z = np.asarray(self.pre.transform(X_raw))
        if self.kind == "tree":
            sv = self._ex.shap_values(Z, check_additivity=False)
            if isinstance(sv, list):
                sv = sv[1]
            sv = np.asarray(sv)
            if sv.ndim == 3:
                sv = sv[:, :, 1]
        else:
            sv = Z * self.model.coef_[0]
        df = pd.DataFrame(sv, columns=self.names).T.groupby(level=0).sum().T
        return df[[c for c in FEATURES if c in df.columns]]

    def global_importance(self, X_raw: pd.DataFrame) -> list[dict]:
        sv = self.contributions(X_raw)
        imp = sv.abs().mean().sort_values(ascending=False)
        return [{"feature": k, "mean_abs_contribution": float(v)} for k, v in imp.items()]
