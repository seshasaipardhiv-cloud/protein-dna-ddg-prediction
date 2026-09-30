"""
Shared Hybrid Specialist Class for Stage 18
===========================================
"""

import numpy as np
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.neighbors import NearestNeighbors
import lightgbm as lgb


class HybridSpecialist:
    """
    Hybrid linear + lightgbm specialist with distance/confidence tracking.
    """
    def __init__(self, spec_cfg):
        self.cfg = spec_cfg
        self.model_type = spec_cfg.get("model_type", "Ridge_GBDT_Hybrid")
        self.alpha = spec_cfg.get("reg_alpha", 1.0)
        self.l1_ratio = spec_cfg.get("l1_ratio", 0.0)
        self.n_estimators = spec_cfg.get("n_estimators", 80)
        self.max_depth = spec_cfg.get("max_depth", 3)
        self.lr = spec_cfg.get("learning_rate", 0.04)

        if "ElasticNet" in self.model_type:
            self.linear = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, random_state=42, max_iter=2000)
        else:
            self.linear = Ridge(alpha=self.alpha, random_state=42)

        self.gbdt = lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.lr,
            num_leaves=2 ** self.max_depth - 1,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbosity=-1
        )
        self.knn = NearestNeighbors(n_neighbors=5, metric='euclidean')

    def fit(self, X, y):
        self.linear.fit(X, y)
        res = y - self.linear.predict(X)
        self.gbdt.fit(X, res)
        self.knn.fit(X)
        return self

    def predict(self, X):
        pred_lin = self.linear.predict(X)
        pred_gbdt = self.gbdt.predict(X)
        # Bounded hybrid combination: 0.6 Linear + 0.4 GBDT
        pred = 0.6 * pred_lin + 0.4 * pred_gbdt
        dists, _ = self.knn.kneighbors(X)
        mean_dist = np.mean(dists, axis=1)
        conf = 1.0 / (1.0 + mean_dist)
        return pred, conf, mean_dist
