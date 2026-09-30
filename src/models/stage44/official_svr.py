"""
Stage 44: Official SVR Model Architecture.
Encapsulates:
  StandardScaler() + SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf')
As discovered in official source pdpredict_new_github.py:1104.
"""

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

def get_official_svr_pipeline():
    """
    Returns an unfitted scikit-learn pipeline matching the exact official implementation:
      make_pipeline(StandardScaler(), SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf'))
    """
    return make_pipeline(
        StandardScaler(),
        SVR(C=5.0, epsilon=0.2, gamma='auto', kernel='rbf')
    )
