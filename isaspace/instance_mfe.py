"""Instance-level versions of PyMFE meta-features (prototype).

PyMFE (0.4.4) computes meta-features of a whole dataset; this module computes,
for each instance, the quantity that the dataset-level measure summarises, or
an explicit adaptation of it (leave-one-out influence, out-of-fold
correctness of a landmarker, the leaf the instance falls in, its distance to
the class centroids, its share of the information-theoretic quantities). The
mapping from each PyMFE measure to the column computed here is in
docs/pymfe_instance/relatorio.md.

Every public function takes X (numeric 2D array, no identifiers) and y
(1D array of labels) and returns a DataFrame with one row per instance. The
groups are independent; `extract_all` runs them one by one, records the time
of each and keeps going when one fails (the failure is returned, not raised).

Conventions:
- "standardized" = z-score per attribute (mean 0, sd 1), as in the statistical
  adaptations and the centroid distances;
- "scaled" = min-max per attribute, as PyMFE does for the complexity group;
- distances are Euclidean (PyMFE's complexity group defaults to Gower, which
  collapses on discrete attributes: known trap of the IC7);
- out-of-fold quantities use StratifiedKFold(N_FOLDS, shuffle, SEED).

Code in English; the report is in Portuguese.
"""

import time
import traceback

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import silhouette_samples
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
N_FOLDS = 10            # PyMFE landmarking default
PCA_VARIANCE = 0.95
EPS_LOG = 1e-12


# ----------------------------------------------------------------- helpers
def _folds(y):
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(
        np.zeros(len(y)), y)


def _standardize(X):
    return StandardScaler().fit_transform(X)


def _minmax(X):
    lo, hi = X.min(axis=0), X.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return (X - lo) / span


def _class_indices(y):
    classes = np.unique(y)
    return classes, [np.flatnonzero(y == c) for c in classes]


def _oof_predictions(X, y, make_model, columns=None):
    """Out-of-fold prediction and probability of the true class.

    columns: callable(X_train, y_train) -> indices of the attributes the model
    uses (landmarkers on one attribute); None = all of them.
    """
    n = len(y)
    pred = np.empty(n, dtype=object)
    p_true = np.full(n, np.nan)
    for tr, te in _folds(y):
        cols = np.arange(X.shape[1]) if columns is None else columns(X[tr], y[tr])
        model = make_model().fit(X[tr][:, cols], y[tr])
        pred[te] = model.predict(X[te][:, cols])
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X[te][:, cols])
            col = np.searchsorted(model.classes_, y[te])
            p_true[te] = proba[np.arange(len(te)), col]
    return pred, p_true


def _importance_rank(X, y):
    """Attributes sorted by increasing DecisionTree importance (PyMFE's
    _rank_feat_importance)."""
    clf = DecisionTreeClassifier(random_state=SEED).fit(X, y)
    return np.argsort(clf.feature_importances_)


# ------------------------------------------------------------- statistical
def statistical(X, y):
    """Per-instance view of the statistical group.

    - st_z_mean_abs, st_z_max_abs: |z-score| of the instance's values, mean
      and max over the attributes (mean/sd/min/max/range per instance: how far
      from the attribute centres the instance sits);
    - st_mahalanobis: Mahalanobis distance to the global mean with a
      ridge-regularised covariance (cov/eigenvalues);
    - st_pca_recon_error: reconstruction error of the standardized instance
      from the PCA components that keep PCA_VARIANCE of the variance
      (eigenvalues: how much of the instance lies outside the main axes);
    - st_n_outlier_attrs: attributes where the value is outside the Tukey
      whiskers (nr_outliers per instance);
    - st_value_commonness: mean relative frequency of the instance's values in
      their columns (sparsity per instance);
    - st_dist_own_centroid, st_dist_other_centroid, st_centroid_ratio:
      distances (standardized space) to the own-class centroid and to the
      nearest other-class centroid, and their ratio (gravity per instance);
    - st_skew_influence, st_kurt_influence: mean over the attributes of
      |statistic(all) - statistic(without the instance)| (jackknife influence
      of the instance on skewness and kurtosis);
    - st_lda_margin: in the LDA projection (can_cor), distance to the nearest
      other-class centroid minus distance to the own-class centroid (in
      sample).
    """
    n, d = X.shape
    Z = _standardize(X.astype(float))
    out = pd.DataFrame(index=range(n))
    out["st_z_mean_abs"] = np.abs(Z).mean(axis=1)
    out["st_z_max_abs"] = np.abs(Z).max(axis=1)
    cov = np.cov(Z, rowvar=False) + 1e-3 * np.eye(d)
    inv = np.linalg.inv(cov)
    out["st_mahalanobis"] = np.sqrt(np.einsum("ij,jk,ik->i", Z, inv, Z))
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    k = int(np.searchsorted(np.cumsum(vals) / vals.sum(), PCA_VARIANCE) + 1)
    proj = Z @ vecs[:, :k]
    out["st_pca_recon_error"] = np.linalg.norm(Z - proj @ vecs[:, :k].T, axis=1)
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    iqr = q3 - q1
    out["st_n_outlier_attrs"] = ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum(axis=1)
    comm = np.empty((n, d))
    for j in range(d):
        _, inv_idx, counts = np.unique(X[:, j], return_inverse=True, return_counts=True)
        comm[:, j] = counts[inv_idx] / n
    out["st_value_commonness"] = comm.mean(axis=1)
    classes, idx = _class_indices(y)
    cents = np.vstack([Z[i].mean(axis=0) for i in idx])
    dist = cdist(Z, cents)
    own = np.searchsorted(classes, y)
    d_own = dist[np.arange(n), own]
    masked = dist.copy()
    masked[np.arange(n), own] = np.inf
    d_other = masked.min(axis=1)
    out["st_dist_own_centroid"] = d_own
    out["st_dist_other_centroid"] = d_other
    out["st_centroid_ratio"] = d_own / np.maximum(d_other, EPS_LOG)
    skew_all = stats.skew(X, axis=0)
    kurt_all = stats.kurtosis(X, axis=0)
    infl_s = np.zeros((n, d))
    infl_k = np.zeros((n, d))
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        mask[i] = False
        infl_s[i] = np.abs(stats.skew(X[mask], axis=0) - skew_all)
        infl_k[i] = np.abs(stats.kurtosis(X[mask], axis=0) - kurt_all)
        mask[i] = True
    out["st_skew_influence"] = np.nanmean(infl_s, axis=1)
    out["st_kurt_influence"] = np.nanmean(infl_k, axis=1)
    lda = LinearDiscriminantAnalysis().fit(Z, y)
    L = lda.transform(Z)
    lcents = np.vstack([L[i].mean(axis=0) for i in idx])
    ldist = cdist(L, lcents)
    l_own = ldist[np.arange(n), own]
    ldist[np.arange(n), own] = np.inf
    out["st_lda_margin"] = ldist.min(axis=1) - l_own
    return out


# ------------------------------------------------------------- info-theory
def _discretize(X, bins=5):
    """Equal-frequency bins per attribute (PyMFE discretizes the numeric
    attributes before the information-theoretic measures); columns with few
    distinct values keep their values."""
    C = np.empty(X.shape, dtype=int)
    for j in range(X.shape[1]):
        col = X[:, j]
        if len(np.unique(col)) <= bins:
            C[:, j] = pd.factorize(col)[0]
        else:
            C[:, j] = pd.qcut(col, q=bins, labels=False, duplicates="drop")
    return C


def info_theory(X, y):
    """Per-instance view of the information-theoretic group.

    With the attributes discretized into equal-frequency bins:
    - it_attr_surprisal_mean: mean over the attributes of -log2 p(bin of the
      instance's value) (attr_ent is the mean of this over the instances);
    - it_class_surprisal: -log2 p(class of the instance) (class_ent);
    - it_joint_surprisal_mean: mean of -log2 p(bin, class) (joint_ent);
    - it_pmi_mean, it_pmi_min: pointwise mutual information
      log2 p(bin, class) / (p(bin) p(class)), mean and min over the
      attributes (mut_inf is the mean of the PMI over the instances; a
      negative PMI means the value is more typical of another class).
    """
    n, d = X.shape
    C = _discretize(X)
    out = pd.DataFrame(index=range(n))
    _, y_codes = np.unique(y, return_inverse=True)
    p_class = np.bincount(y_codes) / n
    out["it_class_surprisal"] = -np.log2(p_class[y_codes])
    surpr = np.empty((n, d))
    joint = np.empty((n, d))
    pmi = np.empty((n, d))
    for j in range(d):
        _, codes = np.unique(C[:, j], return_inverse=True)
        p_bin = np.bincount(codes) / n
        key = codes * len(p_class) + y_codes
        p_joint = np.bincount(key, minlength=len(p_bin) * len(p_class)) / n
        pj = p_joint[key]
        surpr[:, j] = -np.log2(p_bin[codes])
        joint[:, j] = -np.log2(pj)
        pmi[:, j] = np.log2(pj / (p_bin[codes] * p_class[y_codes]))
    out["it_attr_surprisal_mean"] = surpr.mean(axis=1)
    out["it_joint_surprisal_mean"] = joint.mean(axis=1)
    out["it_pmi_mean"] = pmi.mean(axis=1)
    out["it_pmi_min"] = pmi.min(axis=1)
    return out


# ------------------------------------------------------------- model-based
def model_based(X, y):
    """Per-instance view of the model-based group: the leaf of the decision
    tree that the instance falls in, out of fold (the tree is fitted on the
    other folds, PyMFE's DecisionTreeClassifier defaults).

    - mb_leaf_depth: depth of that leaf (tree_depth / leaves_branch);
    - mb_leaf_size_frac: fraction of the training instances in that leaf
      (leaves_corrob);
    - mb_leaf_impurity: Gini impurity of that leaf in training (leaves_homo
      looks at the shape; this is the leaf's purity);
    - mb_path_importance: sum of the tree's feature importances over the
      attributes tested on the instance's path (var_importance);
    - mb_tree_correct: 1 when the leaf's majority class is the instance's
      class (the out-of-fold hit of a full tree).
    """
    n = len(y)
    out = pd.DataFrame(index=range(n), columns=[
        "mb_leaf_depth", "mb_leaf_size_frac", "mb_leaf_impurity", "mb_path_importance",
        "mb_tree_correct"], dtype=float)
    for tr, te in _folds(y):
        tree = DecisionTreeClassifier(random_state=SEED).fit(X[tr], y[tr])
        t = tree.tree_
        depth = np.zeros(t.node_count, dtype=int)
        stack = [(0, 0)]
        while stack:
            node, dep = stack.pop()
            depth[node] = dep
            if t.children_left[node] != -1:
                stack += [(t.children_left[node], dep + 1), (t.children_right[node], dep + 1)]
        leaves = tree.apply(X[te])
        paths = tree.decision_path(X[te])
        imp = tree.feature_importances_
        feat = t.feature
        path_imp = np.array([
            imp[[feat[k] for k in paths[i].indices if feat[k] >= 0]].sum()
            for i in range(len(te))])
        out.loc[te, "mb_leaf_depth"] = depth[leaves]
        out.loc[te, "mb_leaf_size_frac"] = t.n_node_samples[leaves] / len(tr)
        out.loc[te, "mb_leaf_impurity"] = t.impurity[leaves]
        out.loc[te, "mb_path_importance"] = path_imp
        out.loc[te, "mb_tree_correct"] = (tree.predict(X[te]) == y[te]).astype(float)
    return out


# ------------------------------------------------------------- landmarking
def landmarking(X, y):
    """Per-instance view of the landmarking group: out-of-fold hit (0/1) and
    probability of the true class under each of PyMFE's seven landmarkers
    (PyMFE reports the accuracy per fold; here each instance gets its own
    outcome). lm_n_correct counts the landmarkers that got the instance
    right (the per-instance counterpart of the relative group).

    best_node: stump on the most important attribute; random_node: stump on a
    random attribute; worst_node: stump on the least important one;
    linear_discr: LDA; naive_bayes: GaussianNB; one_nn: 1-NN; elite_nn: 1-NN
    on the most important attribute. Importance = DecisionTree importance
    on the training folds, as in PyMFE.
    """
    rng = np.random.default_rng(SEED)
    Z = _standardize(X.astype(float))
    stump = lambda: DecisionTreeClassifier(max_depth=1, random_state=SEED)  # noqa: E731
    marks = {
        "best_node": (stump, lambda Xt, yt: [_importance_rank(Xt, yt)[-1]]),
        "random_node": (stump, lambda Xt, yt: [rng.integers(Xt.shape[1])]),
        "worst_node": (stump, lambda Xt, yt: [_importance_rank(Xt, yt)[0]]),
        "linear_discr": (LinearDiscriminantAnalysis, None),
        "naive_bayes": (GaussianNB, None),
        "one_nn": (lambda: KNeighborsClassifier(n_neighbors=1), None),
        "elite_nn": (lambda: KNeighborsClassifier(n_neighbors=1),
                     lambda Xt, yt: [_importance_rank(Xt, yt)[-1]]),
    }
    out = pd.DataFrame(index=range(len(y)))
    for name, (make, cols) in marks.items():
        pred, p_true = _oof_predictions(Z, y, make, cols)
        out[f"lm_{name}_correct"] = (pred == y).astype(float)
        out[f"lm_{name}_ptrue"] = p_true
    out["lm_n_correct"] = out[[c for c in out.columns if c.endswith("_correct")]].sum(axis=1)
    return out


# -------------------------------------------------------------- clustering
def clustering(X, y):
    """Per-instance view of the clustering group (standardized space,
    Euclidean, classes as clusters):

    - cl_silhouette: the instance's own silhouette (sil is its mean);
    - cl_intra_mean_dist, cl_inter_mean_dist, cl_int_ratio: mean distance to
      the instances of the own class, to the others, and their ratio (the
      INT index and vdb/vdu compare these aggregates per class);
    - cl_pb: point-biserial correlation, for this instance, between its
      distances to the others and "same class" (pb is the correlation over
      all pairs).
    """
    n = len(y)
    Z = _standardize(X.astype(float))
    D = cdist(Z, Z)
    same = (y[:, None] == y[None, :]).astype(float)
    np.fill_diagonal(same, np.nan)
    out = pd.DataFrame(index=range(n))
    out["cl_silhouette"] = silhouette_samples(Z, y)
    intra = np.nanmean(np.where(same == 1, D, np.nan), axis=1)
    inter = np.nanmean(np.where(same == 0, D, np.nan), axis=1)
    out["cl_intra_mean_dist"] = intra
    out["cl_inter_mean_dist"] = inter
    out["cl_int_ratio"] = intra / np.maximum(inter, EPS_LOG)
    pb = np.empty(n)
    for i in range(n):
        m = ~np.isnan(same[i])
        pb[i] = stats.pointbiserialr(same[i][m], D[i][m])[0]
    out["cl_pb"] = pb
    return out


# ----------------------------------------------------------------- concept
def concept(X, y):
    """The four concept measures of PyMFE, which are already computed per
    example and only summarised afterwards (MFEConcept returns the array
    per example): conceptvar, wg_dist, impconceptvar, cohesiveness, on the
    standardized attributes with Euclidean distances."""
    from pymfe.concept import MFEConcept

    Z = _standardize(X.astype(float))
    pre = MFEConcept.precompute_concept_dist(Z, concept_dist_metric="euclidean")
    dist = pre["concept_distances"]
    out = pd.DataFrame(index=range(len(y)))
    out["co_conceptvar"] = MFEConcept.ft_conceptvar(Z, y, concept_distances=dist)
    out["co_wg_dist"] = MFEConcept.ft_wg_dist(Z, concept_distances=dist)
    out["co_impconceptvar"] = MFEConcept.ft_impconceptvar(Z, y, concept_distances=dist)
    out["co_cohesiveness"] = MFEConcept.ft_cohesiveness(Z, concept_distances=dist)
    return out


# -------------------------------------------------------------- complexity
def complexity(X, y):
    """Complexity measures NOT covered by PyHard 2.2.4, per instance (min-max
    scaled attributes, Euclidean distances):

    - cx_hubs: PyMFE's hub score complement of the instance in the
      same-class k-NN graph (hubs);
    - cx_degree, cx_local_cls_coef: degree and local clustering coefficient of
      the instance in that graph (density and cls_coef are their averages);
    - cx_n3_loo: leave-one-out 1-NN error of the instance (N3; kDN in PyHard
      uses k = 5 and a fraction, not the 1-NN outcome);
    - cx_f2_overlap_frac: fraction of the attributes in which the instance's
      value falls inside the overlap interval of its class with another
      class, averaged over the other classes (PyMFE's F2 per instance). On
      OpenML 458 it is identical (Spearman 1.0) to PyHard's F1, which is
      defined the same way: kept only to document the overlap;
    - cx_l1_hinge, cx_l2_correct: out-of-fold hinge loss and hit of a linear
      SVM (LinearSVC, one-vs-rest) for the instance (L1 and L2).
    """
    from pymfe.complexity import MFEComplexity

    n, d = X.shape
    S = _minmax(X.astype(float))
    D = cdist(S, S)
    norm = D / D.max()
    classes, idx = _class_indices(y)
    cls_inds = np.vstack([y == c for c in classes])
    graph = MFEComplexity._build_adjacency_graph(
        N=S, y=y, metric="euclidean", cls_inds=cls_inds, norm_dist_mat=norm)
    out = pd.DataFrame(index=range(n))
    out["cx_hubs"] = 1.0 - np.asarray(graph.hub_score())
    out["cx_degree"] = np.asarray(graph.degree(), dtype=float)
    out["cx_local_cls_coef"] = np.nan_to_num(
        np.asarray(graph.transitivity_local_undirected(mode="zero"), dtype=float))
    Dl = D.copy()
    np.fill_diagonal(Dl, np.inf)
    out["cx_n3_loo"] = (y[Dl.argmin(axis=1)] != y).astype(float)
    own = np.searchsorted(classes, y)
    overlap = np.zeros(n)
    lo = np.vstack([X[i].min(axis=0) for i in idx])
    hi = np.vstack([X[i].max(axis=0) for i in idx])
    for a in range(len(classes)):
        others = [b for b in range(len(classes)) if b != a]
        rows = own == a
        frac = np.zeros((rows.sum(), len(others)))
        for k, b in enumerate(others):
            o_lo, o_hi = np.maximum(lo[a], lo[b]), np.minimum(hi[a], hi[b])
            inside = (X[rows] >= o_lo) & (X[rows] <= o_hi) & (o_hi >= o_lo)
            frac[:, k] = inside.mean(axis=1)
        overlap[rows] = frac.mean(axis=1)
    out["cx_f2_overlap_frac"] = overlap
    Z = _standardize(X.astype(float))
    hinge = np.full(n, np.nan)
    correct = np.full(n, np.nan)
    for tr, te in _folds(y):
        svm = LinearSVC(max_iter=5000, random_state=SEED).fit(Z[tr], y[tr])
        scores = svm.decision_function(Z[te])
        if scores.ndim == 1:
            # binary problem: one signed distance, positive for classes_[1]
            own_score = np.where(y[te] == svm.classes_[1], scores, -scores)
        else:
            col = np.searchsorted(svm.classes_, y[te])
            own_score = scores[np.arange(len(te)), col]
        hinge[te] = np.maximum(0.0, 1.0 - own_score)
        correct[te] = (svm.predict(Z[te]) == y[te]).astype(float)
    out["cx_l1_hinge"] = hinge
    out["cx_l2_correct"] = correct
    return out


# ------------------------------------------------------------------ driver
GROUPS = {
    "statistical": statistical,
    "info_theory": info_theory,
    "model_based": model_based,
    "landmarking": landmarking,
    "clustering": clustering,
    "concept": concept,
    "complexity": complexity,
}


def extract_all(X, y, groups=None):
    """Run every group; return (features DataFrame, timings {group: s},
    failures {group: traceback text})."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    frames, timings, failures = [], {}, {}
    for name in groups or GROUPS:
        start = time.perf_counter()
        try:
            frames.append(GROUPS[name](X, y))
        except Exception:  # noqa: BLE001 -- a failed group must not stop the others
            failures[name] = traceback.format_exc()
        timings[name] = round(time.perf_counter() - start, 2)
    table = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=range(len(y)))
    return table, timings, failures
