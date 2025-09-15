try:
    from scipy.spatial import cKDTree as KDTree
except Exception:
    KDTree = None
