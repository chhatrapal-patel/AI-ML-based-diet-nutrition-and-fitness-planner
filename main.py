
# Nutrition and fitness planner
 
import os
import json
import pickle
import math
import sys
import numpy as np
import pandas as pd
import matplotlib
# Keep a GUI backend when VS Code/desktop Python provides one. On servers and
# CI, use Agg so plots can still be saved without a display.
if (not os.environ.get("DISPLAY") and sys.platform != "win32"
        and not sys.stdout.isatty() and os.environ.get("TERM_PROGRAM") != "vscode"
        and os.environ.get("MPLBACKEND") is None):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Use the same random seed for repeatable results

RNG = np.random.RandomState(42)

ROOT       = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(ROOT, "data", "raw", "food", "ifct2017", "index.csv")
EXER_PATH  = os.path.join(ROOT, "data", "raw", "workout", "exercises", "exercises.json")
VIZ_DIR    = os.path.join(ROOT, "visualizations")
MODEL_DIR  = os.path.join(ROOT, "models")
os.makedirs(VIZ_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def finish_plot(fig, filename):
    """Save a plot and show it during an interactive local run (e.g. VS Code)."""
    path = os.path.join(VIZ_DIR, filename)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print("Saved:", path)
    backend = matplotlib.get_backend().lower()
    interactive_backend = not any(name in backend for name in ("agg", "pdf", "svg", "ps", "template"))
    if interactive_backend and (sys.stdout.isatty() or os.environ.get("TERM_PROGRAM") == "vscode"):
        print("Displaying plot; close the plot window to continue.")
        plt.show()
    else:
        plt.close(fig)


# PHASE 1: LOAD DATA

def load_datasets():
    """Load the primary nutrition dataset (IFCT-2017) and the exercise catalog."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not os.path.exists(EXER_PATH):
        raise FileNotFoundError(f"Exercise catalog not found: {EXER_PATH}")

    food = pd.read_csv(DATA_PATH, low_memory=False)
    with open(EXER_PATH, "r") as fh:
        exercises = json.load(fh)
    return food, exercises

# Scale features to a similar range

class StandardScaler:
    """Scale each feature using the training data mean and standard deviation."""
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

# Split data into training and test sets

def train_test_split(X, y, test_frac=0.2, stratified=False, seed=42):
    """
    Manual split. Returns (x_train, x_test, y_train, y_test).
    If stratified=True, preserves class proportions via round-robin per class.
    """
    rng = np.random.RandomState(seed)
    n = len(X)
    if not stratified:
        idx = rng.permutation(n)
        cut = int(n * (1 - test_frac))
        tr, te = idx[:cut], idx[cut:]
    else:
        # Correct per-class stratified split: draw test_frac from EACH class so
        # class proportions are preserved and every class is represented in both
        # train and test (avoids the "all test rows = majority class" failure).
        y_arr = np.asarray(y)
        tr, te = [], []
        for c in np.unique(y_arr):
            idx_c = rng.permutation(np.where(y_arr == c)[0])
            cut_c = int(len(idx_c) * (1 - test_frac))
            tr.extend(idx_c[:cut_c].tolist())
            te.extend(idx_c[cut_c:].tolist())
        return (np.asarray(X)[tr], np.asarray(X)[te],
                np.asarray(y)[tr], np.asarray(y)[te])
    return (np.asarray(X)[tr], np.asarray(X)[te],
            np.asarray(y)[tr], np.asarray(y)[te])


# Evaluation metrics

def accuracy(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))

def confusion_matrix(y_true, y_pred, labels=None):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = list(labels)
    mat = np.zeros((len(labels), len(labels)), dtype=int)
    idx = {l: i for i, l in enumerate(labels)}
    for t, p in zip(y_true, y_pred):
        mat[idx[t], idx[p]] += 1
    return mat, labels

def precision_recall_f1(y_true, y_pred, pos_label=1):
    # Convert inputs to arrays so comparisons work element by element.
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    tp = int(np.sum((y_true == pos_label) & (y_pred == pos_label)))
    fp = int(np.sum((y_true != pos_label) & (y_pred == pos_label)))
    fn = int(np.sum((y_true == pos_label) & (y_pred != pos_label)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1

def mae(y, p):  return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))
def mse(y, p):  return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))
def rmse(y, p): return math.sqrt(mse(y, p))
def r2(y, p):
    y = np.asarray(y, dtype=float); p = np.asarray(p, dtype=float)
    ss_res = np.sum((y - p) ** 2); ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot else 0.0

def macro_f1(y_true, y_pred):
    from collections import Counter
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes = np.unique(np.concatenate([y_true, y_pred]))
    scores = []
    for c in classes:
        yt = (y_true == c).astype(int); yp = (y_pred == c).astype(int)
        prec, rec, f1 = precision_recall_f1(yt, yp, pos_label=1)
        scores.append(f1)
    return float(np.mean(scores))


# Model definitions
#
# Keep the implementations together here so the training flow below is easy to
# follow. Every estimator in this section is implemented in this project.
# The food-group classifiers are fitted in phase 7, tuned on validation data in
# phase 8, and evaluated on the held-out test data in phase 9. Regression,
# diet-tag classification, and clustering have separate tasks and reports.

# K-nearest neighbours classifier and regressor

class KNN:
    """Euclidean-distance K-Nearest Neighbours. mode='class' votes, 'reg' averages."""
    def __init__(self, k=5, mode="class"):
        self.k = k
        self.mode = mode
        self.X_ = None
        self.y_ = None

    def fit(self, X, y):
        self.X_ = np.asarray(X, dtype=float)
        self.y_raw_ = np.asarray(y)
        # Convert labels to numbers for counting votes.
        uniq, y_idx = np.unique(self.y_raw_, return_inverse=True)
        self.y_ = y_idx
        self.classes_ = uniq
        return self

    def _distances(self, x):
        diff = self.X_ - x
        return np.sqrt(np.sum(diff * diff, axis=1))

    def predict(self, X, weights="uniform"):
        
        X = np.asarray(X, dtype=float)
        nclasses = len(self.classes_)
        out_idx = []
        for x in X:
            d = self._distances(x)
            order = np.argsort(d)
            neigh = order[: self.k]
            knn_y = self.y_[neigh]
            if self.mode == "reg":
                out_idx.append(float(np.mean(self.y_raw_[neigh])))
                continue
            if weights == "distance" and d[neigh].min() > 0:
                w = 1.0 / (d[neigh] + 1e-9)
                votes = np.bincount(knn_y, weights=w, minlength=nclasses)
            else:
                votes = np.bincount(knn_y, minlength=nclasses)
            best = int(np.argmax(votes))
            # If votes tie, use the closest neighbour.
            if np.sum(votes == votes[best]) > 1:
                best = knn_y[0]
            out_idx.append(best)
        if self.mode == "reg":
            return np.array(out_idx)
        return self.classes_[np.array(out_idx)]


# Decision tree using information gain

def _entropy(y):
    _, counts = np.unique(y, return_counts=True)
    p = counts / counts.sum()
    return -np.sum(p * np.log2(p + 1e-12))

class DecisionTree:
    """Build a classification tree by splitting features at useful thresholds."""
    def __init__(self, max_depth=None, min_samples_split=2, class_weight=None,
                 max_features=None, seed=42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.class_weight = class_weight     # None (uniform) or 'balanced'
        self.max_features = max_features    # None, integer, or 'sqrt' per split
        self.seed = seed
        self._rng = None
        self.class_weights_ = None
        self.tree_ = None

    def _we(self, y):
        """Calculate entropy, optionally giving rare classes more weight."""
        if self.class_weights_ is None:
            return _entropy(y)
        tot_w = 0.0
        for c in np.unique(y):
            tot_w += self.class_weights_[c] * int(np.sum(y == c))
        if tot_w <= 0:
            return 0.0
        ent = 0.0
        for c in np.unique(y):
            pw = (self.class_weights_[c] * int(np.sum(y == c))) / tot_w
            if pw > 0:
                ent -= pw * np.log2(pw + 1e-12)
        return ent

    def _leaf_class(self, ys):
        """Choose the most common class for a leaf."""
        vals, cnts = np.unique(ys, return_counts=True)
        if self.class_weights_ is not None:
            weights = [self.class_weights_[v] * c for v, c in zip(vals, cnts)]
            return vals[int(np.argmax(weights))]
        return vals[int(np.argmax(cnts))]

    def _best_split(self, X, y):
        # Try the midpoints between feature values as split points.
        n_features = X.shape[1]
        best = None
        base = self._we(y)
        feature_indices = np.arange(n_features)
        if self.max_features == "sqrt":
            take = max(1, int(math.sqrt(n_features)))
            feature_indices = self._rng.choice(feature_indices, take, replace=False)
        elif isinstance(self.max_features, int):
            take = max(1, min(n_features, self.max_features))
            feature_indices = self._rng.choice(feature_indices, take, replace=False)
        for f in feature_indices:
            col = X[:, f]
            uniq = np.unique(col)
            if len(uniq) < 2:
                continue
            thresholds = 0.5 * (uniq[:-1] + uniq[1:])
            for thr in thresholds:
                left = y[col <= thr]
                right = y[col > thr]
                if len(left) == 0 or len(right) == 0:
                    continue
                n_samp = len(y)
                weighted = (len(left) * self._we(left) +
                            len(right) * self._we(right)) / n_samp
                gain = base - weighted
                if best is None or gain > best[0]:
                    best = (gain, f, thr)
        return best

    def _build(self, X, y, depth):
        if len(np.unique(y)) == 1:
            return {"leaf": True, "class": y[0], "n": len(y)}
        if (self.max_depth is not None and depth >= self.max_depth) or \
           len(y) < self.min_samples_split or len(np.unique(X, axis=0)) == 1:
            return {"leaf": True, "class": self._leaf_class(y), "n": len(y)}
        split = self._best_split(X, y)
        if split is None or split[0] <= 0:
            return {"leaf": True, "class": self._leaf_class(y), "n": len(y)}
        _, f, thr = split
        left = X[:, f] <= thr
        return {
            "leaf": False, "feature": f, "value": thr, "gain": split[0],
            "left":  self._build(X[left],  y[left],  depth + 1),
            "right": self._build(X[~left], y[~left], depth + 1),
        }

    def fit(self, X, y):
        X = np.asarray(X); y = np.asarray(y)
        self._rng = np.random.RandomState(self.seed)
        if self.class_weight == "balanced":
            vals, cnts = np.unique(y, return_counts=True)
            n = len(y); nc = len(vals)
            self.class_weights_ = dict((v, n / (nc * c)) for v, c in zip(vals, cnts))
        else:
            self.class_weights_ = None
        self.tree_ = self._build(X, y, 0)
        return self

    def _walk(self, node, x):
        if node.get("leaf"):
            return node["class"]
        if x[node["feature"]] <= node["value"]:
            return self._walk(node["left"], x)
        return self._walk(node["right"], x)

    def predict(self, X):
        X = np.asarray(X)
        return np.array([self._walk(self.tree_, x) for x in X])


class RandomForest:
    """Bootstrap ensemble of project DecisionTrees with random split features."""
    def __init__(self, n_estimators=15, max_depth=8, min_samples_split=3,
                 class_weight="balanced", seed=42):
        self.n_estimators = max(1, int(n_estimators))
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.class_weight = class_weight
        self.seed = seed
        self.trees_ = []
        self.classes_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        rng = np.random.RandomState(self.seed)
        self.classes_ = np.unique(y)
        self.trees_ = []
        for _ in range(self.n_estimators):
            sample_idx = rng.randint(0, len(X), size=len(X))  # bootstrap sample
            tree_seed = int(rng.randint(0, 2**31 - 1))
            tree = DecisionTree(max_depth=self.max_depth,
                                min_samples_split=self.min_samples_split,
                                class_weight=self.class_weight,
                                max_features="sqrt", seed=tree_seed)
            tree.fit(X[sample_idx], y[sample_idx])
            self.trees_.append(tree)
        return self

    def predict(self, X):
        if not self.trees_:
            raise ValueError("RandomForest must be fitted before predict().")
        votes = np.stack([tree.predict(X) for tree in self.trees_], axis=0)
        out = []
        for row in votes.T:
            values, counts = np.unique(row, return_counts=True)
            out.append(values[np.argmax(counts)])
        return np.asarray(out)


# Logistic regression trained with gradient descent

class LogisticRegression:
    """Logistic regression for binary and multi-class classification."""
    def __init__(self, learning_rate=0.1, iterations=1000, classes=None):
        self.lr = learning_rate
        self.iters = iterations
        self.classes = classes            # if multi, OvR
        self.w_ = None
        self.models_ = {}                 # class -> (theta)
        self.loss_history_ = []

    def _sigmoid(self, z):
        z = np.clip(z, -700, 700)
        return 1.0 / (1.0 + np.exp(-z))

    def _fit_one(self, X, y_bin, class_weight=1.0):
        """Train one binary classifier using gradient descent."""
        m, n = X.shape
        theta = np.zeros(n)
        vel = np.zeros(n)
        beta = 0.9                      # momentum
        loss_hist = []
        w = y_bin * class_weight + (1 - y_bin) * 1.0   # weight positives extra
        for i in range(self.iters):
            z = X @ theta
            h = self._sigmoid(z)
            eps = 1e-12
            loss = -np.mean(w * (y_bin * np.log(h + eps) +
                                 (1 - y_bin) * np.log(1 - h + eps)))
            grad = (1 / m) * (X.T @ ((h - y_bin) * w))
            vel = beta * vel + (1 - beta) * grad
            theta = theta - self.lr * vel
            if i % 50 == 0:
                loss_hist.append(loss)
        return theta, loss_hist

    def _class_weight(self, y):
        """Give less frequent classes a higher weight."""
        vals, counts = np.unique(y, return_counts=True)
        n_classes = len(vals)
        tot = len(y)
        return dict((v, tot / (n_classes * max(c, 1))) for v, c in zip(vals, counts))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        # Add a bias term so the model can learn an intercept.
        Xb = np.column_stack([np.ones(len(X)), X])
        uniq = np.unique(y)
        n_classes = len(uniq)
        # Use one-vs-rest when there are more than two classes.
        if self.classes is not None and len(self.classes) > 1:
            classes = sorted(self.classes)
        else:
            classes = sorted(uniq)
        cw = self._class_weight(y)
        if len(classes) == 2:
            # For two classes, train one binary classifier.
            pos = classes[1]
            ybin = (y == pos).astype(int)
            theta, hist = self._fit_one(Xb, ybin, class_weight=cw[pos])
            self.w_ = theta
            self.models_[pos] = theta
            self.loss_history_ = hist
            self.classes = classes
        else:
            # For multiple classes, train one classifier per class.
            for c in classes:
                ybin = (y == c).astype(int)
                theta, hist = self._fit_one(Xb, ybin, class_weight=cw[c])
                self.models_[c] = theta
            self.loss_history_ = hist
            self.w_ = self.models_[classes[0]]
            self.classes = classes
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        Xb = np.column_stack([np.ones(len(X)), X])
        if len(self.models_) == 1:
            theta = self.models_[list(self.models_.keys())[0]]
            p = self._sigmoid(Xb @ theta)
            return p
        # OvR: softmax-like normalization of sigmoid scores
        scores = np.column_stack([self._sigmoid(Xb @ self.models_[c]) for c in self.classes])
        return scores / (scores.sum(axis=1, keepdims=True) + 1e-12)

    def predict(self, X):
        if len(self.models_) == 1:
            p = self.predict_proba(X)
            pos = list(self.models_.keys())[0]
            neg = [c for c in self.classes if c != pos][0] if self.classes else 0
            neg = 0 if not self.classes else neg
            return np.where(p >= 0.5, pos, neg)
        prob = self.predict_proba(X)
        return np.array([self.classes[i] for i in np.argmax(prob, axis=1)])


# Linear regression model

class LinearRegression:
    """Multiple linear regression. Supports gradient-descent training."""
    def __init__(self, learning_rate=0.01, iterations=2000):
        self.lr = learning_rate
        self.iters = iterations
        self.w_ = None
        self.loss_history_ = []

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xb = np.column_stack([np.ones(len(X)), X])
        m, n = Xb.shape
        w = np.zeros(n)
        loss = []
        for i in range(self.iters):
            pred = Xb @ w
            err = pred - y
            j = (1 / (2 * m)) * np.sum(err ** 2)
            grad = (1 / m) * (Xb.T @ err)
            w = w - self.lr * grad
            if i % 100 == 0:
                loss.append(j)
        self.w_ = w
        self.loss_history_ = loss
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        Xb = np.column_stack([np.ones(len(X)), X])
        return Xb @ self.w_

    def normal_equations(self, X, y):
        """Closed-form OLS: w = (XᵀX)⁻¹ Xᵀ y  (returns coefficient vector)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xb = np.column_stack([np.ones(len(X)), X])
        return np.linalg.pinv(Xb.T @ Xb) @ (Xb.T @ y)


# K-means clustering

class KMeans:
    def __init__(self, k=4, iterations=100, seed=42):
        self.k = k
        self.iters = iterations
        self.seed = seed
        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.RandomState(self.seed)
        # random initial centroids from data points
        init_idx = rng.choice(len(X), size=self.k, replace=False)
        centroids = X[init_idx].astype(float)
        for _ in range(self.iters):
            dists = self._pairwise_dist(X, centroids)
            labels = np.argmin(dists, axis=1)
            new_cent = np.zeros_like(centroids)
            for j in range(self.k):
                members = X[labels == j]
                if len(members) == 0:
                    # Reuse a data point if a cluster has no members.
                    new_cent[j] = X[rng.randint(len(X))]
                else:
                    new_cent[j] = members.mean(axis=0)
            if np.allclose(new_cent, centroids):
                centroids = new_cent
                break
            centroids = new_cent
        self.centroids_ = centroids
        dists = self._pairwise_dist(X, centroids)
        self.labels_ = np.argmin(dists, axis=1)
        self.inertia_ = float(np.sum(np.min(dists, axis=1) ** 2))
        return self

    def _pairwise_dist(self, X, C):
        # Calculate distances from each row to each centroid.
        X2 = np.sum(X * X, axis=1)[:, None]
        C2 = np.sum(C * C, axis=1)[None, :]
        return np.sqrt(np.maximum(X2 + C2 - 2 * (X @ C.T), 0))

# PHASE 2: EXPLORE THE DATA

def phase_02_dataset_eda(food, exercises):
    print("\n" + "=" * 72)
    print("PHASE 2: DATASET OVERVIEW AND EXPLORATION")
    print("=" * 72)
    print(f"Rows: {food.shape[0]}, Columns: {food.shape[1]}")
    print(f"Food groups (grup): {food['grup'].nunique()} classes")

    # core macro/nutrition columns
    macro_cols = ["enerc", "protcnt", "choavldf", "fatce", "fibtg"]
    print("\nCore columns present:",
          [c for c in macro_cols if c in food.columns])
    print("\n.describe() of core macros (per 100 g):")
    print(food[macro_cols].describe().round(2).to_string())
    print("\nMissing values in core cols:", food[macro_cols].isnull().sum().to_dict())
    print("Duplicate rows:", int(food.duplicated().sum()))
    print("Diet tags:", food['tags'].value_counts().to_dict())

    # --- EDA plots ---
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.ravel(), macro_cols):
        food[col].hist(bins=30, ax=ax)
        ax.set_title(f"Distribution of {col}")
        ax.set_xlabel(col); ax.set_ylabel("count")
    fig.tight_layout()
    fp = os.path.join(VIZ_DIR, "eda_macros.png")
    finish_plot(fig, os.path.basename(fp))

    # class distribution of food groups
    fig, ax = plt.subplots(figsize=(12, 6))
    vc = food['grup'].value_counts()
    vc.plot(kind="bar", ax=ax)
    ax.set_title("Food-group class distribution (target for classification)")
    ax.set_xlabel("Food group"); ax.set_ylabel("count")
    fig.tight_layout()
    fp = os.path.join(VIZ_DIR, "eda_food_groups.png")
    finish_plot(fig, os.path.basename(fp))

    print(f"\nExercise catalog: {len(exercises)} exercises")
    return macro_cols

# PHASE 3: CHECK DATA QUALITY

def phase_03_data_quality(food, macro_cols):
    print("\n" + "=" * 72)
    print("PHASE 3: DATA QUALITY CHECKS")
    print("=" * 72)
    # invalid/impossible values in nutrition (no negatives expected)
    neg = {c: int((food[c] < 0).sum()) for c in macro_cols if c in food.columns}
    print("Negative nutritional values:", {k: v for k, v in neg.items() if v})
    # rows with all core macros zero -> no nutrient value, drop
    blank = (food[macro_cols] == 0).all(axis=1).sum()
    print("Rows with all core macros = 0 (to drop):", int(blank))
    print("Food-group cardinality per class:")
    print(food['grup'].value_counts().to_string())
    return blank

# PHASE 4: CLEAN DATA AND CREATE FEATURES

def phase_04_preprocess_features(food, macro_cols):
    print("\n" + "=" * 72)
    print("PHASE 4: DATA CLEANING AND FEATURE ENGINEERING")
    print("=" * 72)
    df = food.copy()
    # drop unusable rows   (missing name, or zero nutrition)
    df = df[df['name'].notna()]
    df = df[~(df[macro_cols] == 0).all(axis=1)].copy()
    # IFCT energy is stored in kJ per 100 g; convert it to kcal.
    df['enerc_kcal'] = df['enerc'] / 4.184
    # Add simple vegetarian and non-vegetarian flags.
    df['is_nonveg'] = df['tags'].fillna('').str.contains('nonveg').astype(int)
    df['is_veg'] = 1 - df['is_nonveg']
    # Estimate calories contributed by protein, carbs and fat.
    df['prot_kcal'] = df['protcnt'] * 4.0
    df['carb_kcal'] = df['choavldf'] * 4.0
    df['fat_kcal']  = df['fatce'] * 9.0
    print("After cleaning: rows =", len(df))
    print("Feature set ready: macros + engineered (prot/carb/fat kcal, veg flags)")
    return df

# PHASE 5: SELECT FEATURES

def phase_05_select_features(df):
    print("\n" + "=" * 72)
    print("PHASE 5: FEATURE SELECTION")
    print("=" * 72)
    # 5 core macros + 16 measurable nutrient columns (all NaN-free after
    # cleaning) that empirically lift classifier accuracy. The 5 core macros
    # still drive the user-facing content-based recommender (phases 13-14);
    # this expanded set is used for the trained ML food-group classifier.
    feature_cols = ["enerc_kcal", "protcnt", "choavldf", "fatce", "fibtg",
              "water", "ash", "starch", "vitc", "vitd", "vite",
              "ca", "fe", "mg", "mn", "zn", "k", "na", "p", "se", "cu"]
    print("Selected feature set (X, %d):" % len(feature_cols), feature_cols)
    print("Selected target (y): 'grup' (food group, for classification)")
    print("Secondary target: 'enerc_kcal' (calories, for regression demo)")
    return feature_cols

# PHASES 6-7: PREPARE DATA, THEN RUN EACH SUPERVISED MODEL

def phase_06_split_scale(X, y):
    x_train, x_test, y_train, y_test = train_test_split(X, y, test_frac=0.2,
                                              stratified=True, seed=42)
    sc = StandardScaler()
    x_train_scaled = sc.fit_transform(x_train)
    x_test_scaled = sc.transform(x_test)          # same params as train (no leakage)
    return x_train, x_test, y_train, y_test, x_train_scaled, x_test_scaled, sc

def phase_07_train_models(df, feature_cols):
    print("\n" + "=" * 72)
    print("PHASE 7: TRAIN MODELS")
    print("Food-group classifiers are fitted here; their final test scores follow tuning in phase 9.")
    print("=" * 72)

    X = df[feature_cols].values
    y = df['grup'].values
    x_train, x_test, y_train, y_test, x_train_scaled, x_test_scaled, sc = phase_06_split_scale(X, y)

    print(f"Train: {len(y_train)} | Test: {len(y_test)} | Classes: {len(np.unique(y))}")

    print("\n[1/3] FOOD-GROUP CLASSIFIERS — training split")
    models = {}
    # Initial fit demonstrates the KNN implementation; phase 8 selects k on
    # validation data and phase 9 refits the final choice before test scoring.
    print("  Training initial KNN (k=5, distance-weighted voting)...")
    knn = KNN(k=5, mode="class").fit(x_train_scaled, y_train)
    models['KNN'] = knn
    # Decision Tree (balanced class weights to lift minority food-group recall)
    print("  Training Decision Tree (depth=8, balanced class weights)...")
    dt = DecisionTree(max_depth=8, min_samples_split=3,
                      class_weight="balanced").fit(x_train_scaled, y_train)
    models['DecisionTree'] = dt
    # Logistic Regression (OvR, momentum + inverse-frequency class weights)
    print("  Training Logistic Regression (one-vs-rest, gradient descent)...")
    lr = LogisticRegression(learning_rate=0.3, iterations=3000,
                            classes=list(np.unique(y))).fit(x_train_scaled, y_train)
    models['LogisticRegression'] = lr

    print("  Training Random Forest (15 bootstrap trees; random features per split)...")
    rf = RandomForest(n_estimators=15, max_depth=8, min_samples_split=3,
                      class_weight="balanced", seed=42).fit(x_train_scaled, y_train)
    models['RandomForest'] = rf

    # Do not inspect the final test labels here. Hyperparameters are selected
    # later on an inner validation split; phase 9 uses the held-out test once.
    results = {}
    print("  KNN, Decision Tree, Logistic Regression, and Random Forest are fitted.")
    print("  Final held-out test scores will be printed after validation tuning.")

    print("\n[2/3] LINEAR REGRESSION — train, then test kcal/100g predictions")
    print("  Inputs: protein, carbohydrate, fat, and fiber per 100 g.")
    # predict kcal (enerc_kcal) from macros. Standardize BOTH X and y so
    # gradient descent converges; metrics are scale-invariant for R² but we
    # convert back for MAE/RMSE.
    yc = df['enerc_kcal'].values.astype(float)
    Xc = df[['protcnt', 'choavldf', 'fatce', 'fibtg']].values.astype(float)
    # NOTE: the regression gets its OWN random (non-stratified) split. The
    # classifier split stratifies by food group, which perturbs the calorie
    # distribution between train/test (test ends up with low mean kcal but a
    # few 300+ kcal starchy staples), collapsing out-of-sample R². For a
    # regression task we want a representative random split, so we do not reuse
    # phase_06_split_scale here.
    rng_reg = np.random.RandomState(0)
    idx = np.arange(len(Xc)); rng_reg.shuffle(idx)
    n_tr = int(0.8 * len(idx)); tr = idx[:n_tr]; te = idx[n_tr:]
    sc_c = StandardScaler().fit(Xc[tr]); calorie_train_scaled = sc_c.transform(Xc[tr]); calorie_test_scaled = sc_c.transform(Xc[te])
    calorie_train_labels, calorie_test_labels = yc[tr], yc[te]
    sc_y = StandardScaler()
    calorie_train_scaled_labels = sc_y.fit_transform(calorie_train_labels.reshape(-1, 1)).ravel()
    calorie_test_scaled_labels = sc_y.transform(calorie_test_labels.reshape(-1, 1)).ravel()
    print(f"  Training Linear Regression on {len(tr)} rows; testing on {len(te)} held-out rows...")
    lr_reg = LinearRegression(learning_rate=0.1, iterations=3000).fit(calorie_train_scaled, calorie_train_scaled_labels)
    pred_te_z = lr_reg.predict(calorie_test_scaled)
    pred_te_kcal = (pred_te_z * sc_y.std_[0]) + sc_y.mean_[0]
    print("\n  LinearRegression (calories ~ macros):")
    print(f"    test MAE={mae(calorie_test_labels, pred_te_kcal):.1f} kcal | RMSE={rmse(calorie_test_labels, pred_te_kcal):.1f} | R²={r2(calorie_test_labels, pred_te_kcal):.3f}")
    # Honest reference: OLS on full data gives the best linear fit achievable
    ols = lr_reg.normal_equations(Xc, yc)
    ols_pred = np.column_stack([np.ones(len(Xc)), Xc]) @ ols
    print(f"    Full-data OLS reference R² = {r2(yc, ols_pred):.3f} (reference fit, not held-out test performance)")
    bias, b_prot, b_carb, b_fat, b_fib = ols
    print(f"    OLS coefficients (per 1 g): protein={b_prot:.2f}, carbs={b_carb:.2f}, fat={b_fat:.2f}, fiber={b_fib:.2f}")
    # loss plot
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(lr_reg.loss_history_, marker='o')
    ax.set_title("Linear Regression: loss vs iterations (standardized y)")
    ax.set_xlabel("iterations (x50)"); ax.set_ylabel("MSE/2")
    fig.tight_layout(); fp = os.path.join(VIZ_DIR, "reg_loss.png")
    finish_plot(fig, os.path.basename(fp))

    # regression diagnostic 1: predicted vs actual (kcal/100g, test set)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(calorie_test_labels, pred_te_kcal, s=18, alpha=0.6, color="#0f766e")
    lo, hi = min(float(calorie_test_labels.min()), float(pred_te_kcal.min())), max(float(calorie_test_labels.max()), float(pred_te_kcal.max()))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect fit")
    ax.set_xlabel("actual kcal/100g"); ax.set_ylabel("predicted kcal/100g")
    ax.set_title(f"Calorie regression — predicted vs actual (R² = {r2(calorie_test_labels, pred_te_kcal):.3f})")
    ax.legend()
    fig.tight_layout(); fp = os.path.join(VIZ_DIR, "reg_scatter.png")
    finish_plot(fig, os.path.basename(fp))

    # regression diagnostic 2: residuals
    yc_te_a = np.asarray(calorie_test_labels, dtype=float); pred_te_a = np.asarray(pred_te_kcal, dtype=float)
    resid = yc_te_a - pred_te_a
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].scatter(pred_te_a, resid, s=18, alpha=0.6, color="#fb8b2c")
    ax[0].axhline(0, color="k", lw=1); ax[0].set_xlabel("predicted kcal/100g")
    ax[0].set_ylabel("residual (actual - predicted)"); ax[0].set_title("Residuals vs prediction")
    ax[1].hist(resid, bins=25, color="#0f766e", edgecolor="white")
    ax[1].set_xlabel("residual (kcal/100g)"); ax[1].set_ylabel("count")
    ax[1].set_title(f"Residual distribution (MAE = {mae(calorie_test_labels, pred_te_kcal):.1f} kcal)")
    fig.tight_layout(); fp = os.path.join(VIZ_DIR, "reg_residuals.png")
    finish_plot(fig, os.path.basename(fp))

    print("\n[3/3] LOGISTIC REGRESSION — train, then test vegetarian/non-vegetarian tags")
    # Stratified on is_nonveg itself (NOT on food group). Reusing the food-group
    # split here sent every nonveg sample to train and left a test set of only
    # veg rows -> accuracy 1.0 with meaningless P/R/F1. So we make a dedicated
    # binary-stratified split.
    yv = df['is_nonveg'].values
    veg_train, veg_test, veg_train_labels, veg_test_labels = train_test_split(X, yv, test_frac=0.2,
                                                  stratified=True, seed=7)
    sc_v = StandardScaler()
    veg_train_scaled = sc_v.fit_transform(veg_train); veg_test_scaled = sc_v.transform(veg_test)
    print(f"  Training binary Logistic Regression on {len(veg_train_labels)} rows; testing on {len(veg_test_labels)}...")
    lr_v = LogisticRegression(learning_rate=0.3, iterations=3000).fit(veg_train_scaled, veg_train_labels)
    pv = lr_v.predict(veg_test_scaled)
    prec, rec, f1 = precision_recall_f1(veg_test_labels, pv)
    print(f"\n  Veg/Nonveg binary classifier test_acc={accuracy(veg_test_labels, pv):.3f} "
          f"precision={prec:.3f} recall={rec:.3f} F1={f1:.3f}")

    return (x_train, x_test, y_train, y_test, x_train_scaled, x_test_scaled, sc, results,
            lr_reg, ols, df, feature_cols, X, y, models)

# PHASE 8: TUNE MODEL SETTINGS

def phase_08_tune_models(x_train, y_train):
    print("\n" + "=" * 72)
    print("PHASE 8: TUNE CLASSIFIERS ON VALIDATION DATA")
    print("=" * 72)

    # Split only the outer training data. The final test set is not used to
    # select hyperparameters.
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_frac=0.2, stratified=True, seed=101)
    inner_scaler = StandardScaler().fit(x_fit)
    x_fit = inner_scaler.transform(x_fit)
    x_val = inner_scaler.transform(x_val)
    tuned = {}

    # ---- KNN: validation macro-F1 vs K ----
    print("KNN: validation scores vs K")
    ks, k_scores = [], []
    for k in [3, 5, 7, 9, 11, 15]:
        m = KNN(k=k, mode="class").fit(x_fit, y_fit)
        pred = m.predict(x_val, weights="distance")
        score = macro_f1(y_val, pred)
        ks.append(k); k_scores.append(score)
        print(f"  K={k:<3} val_acc={accuracy(y_val, pred):.3f} val_macroF1={score:.3f}")
    tuned["KNN"] = {"k": ks[int(np.argmax(k_scores))]}

    # ---- Decision Tree: accuracy vs max_depth (balanced weights) ----
    print("Decision Tree (balanced weights): validation macro-F1 vs max_depth")
    ds, d_scores = [], []
    for d in [3, 6, 8, 12, None]:
        m = DecisionTree(max_depth=d, min_samples_split=3,
                         class_weight="balanced").fit(x_fit, y_fit)
        pred = m.predict(x_val); score = macro_f1(y_val, pred)
        ds.append(8 if d is None else d); d_scores.append(score)
        print(f"  depth={str(d):<4} val_acc={accuracy(y_val, pred):.3f} val_macroF1={score:.3f}")
    tuned["DecisionTree"] = {"max_depth": [3, 6, 8, 12, None][int(np.argmax(d_scores))]}

    # ---- Logistic Regression (OvR): accuracy vs learning rate ----
    print("Logistic Regression (OvR): validation macro-F1 vs learning rate")
    lr_classes = list(np.unique(y_fit))
    lrs, lr_scores = [], []
    for lr in [0.05, 0.1, 0.3, 0.5]:
        m = LogisticRegression(learning_rate=lr, iterations=3000,
                               classes=lr_classes).fit(x_fit, y_fit)
        pred = m.predict(x_val); score = macro_f1(y_val, pred)
        lrs.append(lr); lr_scores.append(score)
        print(f"  lr={lr:<5} val_acc={accuracy(y_val, pred):.3f} val_macroF1={score:.3f}")
    tuned["LogisticRegression"] = {"learning_rate": lrs[int(np.argmax(lr_scores))]}

    print("Random Forest: validation macro-F1 vs tree count")
    forest_sizes, forest_scores = [], []
    for count in [5, 10, 15]:
        m = RandomForest(n_estimators=count, max_depth=8, min_samples_split=3,
                         class_weight="balanced", seed=42).fit(x_fit, y_fit)
        pred = m.predict(x_val); score = macro_f1(y_val, pred)
        forest_sizes.append(count); forest_scores.append(score)
        print(f"  trees={count:<3} val_acc={accuracy(y_val, pred):.3f} val_macroF1={score:.3f}")
    tuned["RandomForest"] = {"n_estimators": forest_sizes[int(np.argmax(forest_scores))]}
    tuned["validation_macro_f1"] = {
        "KNN": max(k_scores), "DecisionTree": max(d_scores),
        "LogisticRegression": max(lr_scores), "RandomForest": max(forest_scores),
    }

    # ---- tuning curves ----
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()
    axes[0].plot(ks, k_scores, marker="o", color="#0f766e")
    axes[0].set_title("KNN: accuracy vs K"); axes[0].set_xlabel("K (neighbours)")
    axes[0].set_ylabel("validation macro-F1"); axes[0].set_ylim(0, 1.0)
    axes[1].plot(ds, d_scores, marker="o", color="#fb8b2c")
    axes[1].set_title("Decision Tree: validation macro-F1 vs depth")
    axes[1].set_xlabel("max_depth"); axes[1].set_ylabel("validation macro-F1"); axes[1].set_ylim(0, 1.0)
    axes[2].plot(lrs, lr_scores, marker="o", color="#6366f1")
    axes[2].set_title("Logistic Regression: validation macro-F1 vs lr")
    axes[2].set_xlabel("learning rate"); axes[2].set_ylabel("validation macro-F1"); axes[2].set_ylim(0, 1.0)
    axes[3].plot(forest_sizes, forest_scores, marker="o", color="#b45309")
    axes[3].set_title("Random Forest: validation macro-F1 vs trees")
    axes[3].set_xlabel("number of trees"); axes[3].set_ylabel("validation macro-F1"); axes[3].set_ylim(0, 1.0)
    fig.tight_layout()
    fp = os.path.join(VIZ_DIR, "model_tuning_curves.png")
    finish_plot(fig, os.path.basename(fp))
    return tuned

# PHASE 9: EVALUATE AND COMPARE MODELS

def phase_09_evaluate_models(models_reg, results, x_train_scaled, y_train,
                             x_test_scaled, y_test, df, feature_cols, X, y,
                             tuned_params):
    print("\n" + "=" * 72)
    print("PHASE 9: FINAL TEST — MODEL RESULTS AND COMPARISON")
    print("The held-out test split is used here for the final classifier report.")
    print("=" * 72)
    # Refit selected hyperparameters on all outer training rows, then touch the
    # held-out test split once for final reporting.
    classes = list(np.unique(y_train))
    models_reg["KNN"] = KNN(k=tuned_params["KNN"]["k"], mode="class").fit(x_train_scaled, y_train)
    models_reg["DecisionTree"] = DecisionTree(
        max_depth=tuned_params["DecisionTree"]["max_depth"], min_samples_split=3,
        class_weight="balanced").fit(x_train_scaled, y_train)
    models_reg["LogisticRegression"] = LogisticRegression(
        learning_rate=tuned_params["LogisticRegression"]["learning_rate"],
        iterations=3000, classes=classes).fit(x_train_scaled, y_train)
    models_reg["RandomForest"] = RandomForest(
        n_estimators=tuned_params["RandomForest"]["n_estimators"], max_depth=8,
        min_samples_split=3, class_weight="balanced", seed=42).fit(x_train_scaled, y_train)
    results.clear()
    for name, model in models_reg.items():
        pred_train = model.predict(x_train_scaled)
        pred_test = model.predict(x_test_scaled, weights="distance") if isinstance(model, KNN) else model.predict(x_test_scaled)
        results[name] = (accuracy(y_train, pred_train), accuracy(y_test, pred_test),
                         macro_f1(y_test, pred_test))

    print(f"{'Model':<20}{'TrainAcc':>10}{'TestAcc':>10}{'MacroF1':>10}")
    for name, (a_tr, a_te, f1) in results.items():
        print(f"{name:<20}{a_tr:>10.3f}{a_te:>10.3f}{f1:>10.3f}")

    # Confusion matrix for the best model on the held-out classifier test split.
    validation_scores = tuned_params.get("validation_macro_f1", {})
    best = max(validation_scores, key=validation_scores.get) if validation_scores else max(
        results, key=lambda k: results[k][2])
    best_model = models_reg.get(best)
    best_pred = (best_model.predict(x_test_scaled, weights="distance")
                 if isinstance(best_model, KNN) else best_model.predict(x_test_scaled))
    cm, labels = confusion_matrix(y_test, best_pred)
    print(f"\nSelected using validation macro-F1: {best} "
          f"(validation={validation_scores.get(best, float('nan')):.3f}; "
          f"held-out test accuracy={results[best][1]:.3f}, macro-F1={results[best][2]:.3f})")
    # top classes for readability (terminal text view)
    top = list(labels[:12])
    print("Confusion matrix (first 12 labels), rows=actual cols=predicted:")
    print(cm[:12, :12])

    # ---- evaluation graph 1: model comparison (test accuracy + macro-F1) ----
    names = list(results.keys())
    test_acc = [results[n][1] for n in names]
    macrof1 = [results[n][2] for n in names]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    w = 0.36; x = np.arange(len(names))
    ax.bar(x - w/2, test_acc, w, label="Test accuracy", color="#0f766e")
    ax.bar(x + w/2, macrof1, w, label="Macro-F1", color="#fb8b2c")
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1); ax.legend(); ax.set_title("Food-group classifier comparison")
    ax.set_ylabel("score")
    for i, v in enumerate(test_acc): ax.text(i - w/2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    for i, v in enumerate(macrof1):  ax.text(i + w/2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout(); fp = os.path.join(VIZ_DIR, "model_comparison.png")
    finish_plot(fig, os.path.basename(fp))

    # ---- evaluation graph 2: full confusion-matrix heatmap (best model) ----
    n = cm.shape[0]
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Confusion matrix — {best} (all {n} food groups)")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(labels, fontsize=7)
    # annotate only the (often many) cells with counts >= 1 to avoid clutter
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                        fontsize=6, color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.75, label="count")
    fig.tight_layout(); fp = os.path.join(VIZ_DIR, "confusion_matrix_heatmap.png")
    finish_plot(fig, os.path.basename(fp))

    # ---- evaluation graph 3: per-class recall (best model) ----
    row_sum = cm.sum(axis=1)
    recall = np.where(row_sum > 0, cm.diagonal() / np.maximum(row_sum, 1), 0.0)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(range(n), recall,
           color=["#0f766e" if r >= 0.5 else "#fb8b2c" for r in recall])
    ax.set_xticks(range(n)); ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylim(0, 1.05); ax.set_ylabel("recall")
    ax.set_title(f"Per-class recall — {best} (rows with 0 test samples shown as 0)")
    fig.tight_layout(); fp = os.path.join(VIZ_DIR, "per_class_recall.png")
    finish_plot(fig, os.path.basename(fp))

    # cluster analysis (foods by macro profile)
    print("\nK-MEANS: fit exploratory food clusters and compare inertia for K=2–10")
    Xm = df[feature_cols].values
    sc = StandardScaler().fit(Xm); Xm_s = sc.transform(Xm)
    inertias = []
    for K in range(2, 11):
        km = KMeans(k=K, iterations=100, seed=42).fit(Xm_s)
        inertias.append(km.inertia_)
        if K == 6:
            km6 = km
    print("  inertias:", [round(i, 2) for i in inertias])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(range(2, 11), inertias, marker="o")
    ax.set_title("K-Means elbow (macro profile)")
    ax.set_xlabel("K"); ax.set_ylabel("inertia")
    fig.tight_layout(); fp = os.path.join(VIZ_DIR, "kmeans_elbow.png")
    finish_plot(fig, os.path.basename(fp))

    # visualize clusters (PCA-free: use enerc vs protein)
    fig, ax = plt.subplots(figsize=(9, 6))
    for cl in range(km6.k):
        sel = km6.labels_ == cl
        ax.scatter(Xm_s[sel, 0], Xm_s[sel, 1], s=20, alpha=0.6)
    ax.set_title("K=6 food clusters (standardized enerc vs protein)")
    ax.set_xlabel("enerc (std)"); ax.set_ylabel("protein (std)")
    fig.tight_layout(); fp = os.path.join(VIZ_DIR, "food_clusters.png")
    finish_plot(fig, os.path.basename(fp))
    return best, km6

# PHASE 10: RECOMMEND FOODS

def phase_10_food_recommender(df, target_kcal, target_protein, target_carbs,
                              target_fat, target_fiber, diet="veg", allergies=(),
                              exclude_ids=()):
    """
    Content-based scoring (documented):
        Each macro error is standardized by the population spread so that one
        macro cannot dominate; then combined as a weighted squared error.
            score = Σ_w  ( (target_w - food_w) / std_w ) ** 2
        Diet/allergy filtering happens BEFORE scoring. Foods already selected
        (exclude_ids) are dropped to guarantee meal variety.
    Returns the pool sorted ascending by score (closest match first).
    """
    pool = df.copy()
    pool = _filter_diet(pool, diet)
    if allergies:
        name_l = pool['name'].str.lower()
        for a in allergies:
            a = a.lower()
            pool = pool[~name_l.str.contains(a)]
    if exclude_ids:
        pool = pool[~pool.index.isin(exclude_ids)]
    if len(pool) == 0:
        return pool.iloc[0:0]

    # standardized squared error per macro
    cols = ["enerc_kcal", "protcnt", "choavldf", "fatce", "fibtg"]
    targets = {"enerc_kcal": target_kcal, "protcnt": target_protein,
               "choavldf": target_carbs, "fatce": target_fat, "fibtg": target_fiber}
    score = pd.Series(0.0, index=pool.index)
    for c in cols:
        sd = pool[c].std()
        if sd == 0:
            continue
        score = score + ((pool[c] - targets[c]) / sd) ** 2
    pool = pool.assign(score=score)
    pool = pool.sort_values("score")
    return pool

# PHASE 11: BUILD A DAILY DIET PLAN

def phase_11_diet_plan(df, user, targets, meals=5):
    """
    Balanced, portion-realistic daily meal plan.

    Each meal is a realistic everyday plate (staple + protein + vegetable + fruit
    or nuts), diet-filtered and scaled to that meal's calorie share of the day.
    It reuses the same curated, portion-correct, diet-aware catalog as the
    NUTRITIONIST view, so the "Meals" table and the "Everyday foods" view agree on
    what a day actually contains.  (A naive nearest-macro pick collapsed every meal
    to grains; this fixes that.)  Returns (per_meal_list, daily_totals_dict) for
    the Target-vs-Recommended report.
    """
    diet = normalize_diet(user.get('diet', 'veg'))
    nutri = build_nutritionist(df, user, targets, meals, diet)
    plan = []
    daily = {"kcal": 0.0, "protein": 0.0, "carbs": 0.0, "fat": 0.0, "fiber": 0.0}
    for m in nutri.get("meals", []):
        menu = []
        for f in m.get("plate", []):
            g = f.get("portion_g", 100) / 100.0
            kcal = float(f.get("kcal", 0))
            prot = float(f.get("protein", 0))
            carbs = float(f.get("carbs", 0))
            fat = float(f.get("fat", 0))
            fiber = float(f.get("fiber", 0))
            menu.append({
                "name": f["name"],
                "category": f.get("category", ""),
                "portion_g": f.get("portion_g"),
                "kcal": kcal,                                # portion-scaled
                "protein": prot, "carbs": carbs, "fat": fat, "fiber": fiber,
                # per-100g equivalents (IFCT-style) for reference / charting
                "enerc_kcal": kcal / g, "protcnt": prot / g,
                "choavldf": carbs / g, "fatce": fat / g, "fibtg": fiber / g,
            })
            daily["kcal"] += kcal; daily["protein"] += prot
            daily["carbs"] += carbs; daily["fat"] += fat; daily["fiber"] += fiber
        plan.append(menu)
    return plan, daily

# PHASE 12: RECOMMEND WORKOUTS

MUSCLE_GROUPS = [
    ("chest", ["chest"]), ("back", ["lats", "middle back", "lower back", "traps"]),
    ("shoulders", ["shoulders"]), ("arms", ["biceps", "triceps", "forearms"]),
    ("legs", ["quadriceps", "hamstrings", "calves", "glutes"]),
    ("core", ["abdominals"]),
]

def phase_12_workout_plan(exercises, user, days=5):
    """Build a conservative, goal/experience/equipment-aware weekly split.

    Height, weight and somatotype are not used to guess exercise skill or
    prescribe a load. The person should select a manageable weight using the
    effort cue returned with each exercise. Athlete profiles still need a
    sport-specific assessment before they can receive a true performance plan.
    """
    days = max(0, min(int(days or 0), 6))
    if not days:
        return []
    goal = str(user.get("goal", "general fitness")).lower()
    level = str(user.get("experience", "beginner")).lower()
    level = "advanced" if level in ("expert", "advanced") else level
    equip = str(user.get("equipment", "gym")).lower()
    activity = str(user.get("activity", "moderate")).lower()
    strength_goal = "strength" in goal
    endurance_goal = "endurance" in goal
    muscle_goal = any(term in goal for term in ("muscle", "bulk", "hypertrophy"))

    if activity == "athlete":
        # Without sport, season, or practice-load information, keep this a
        # low-volume general strength-support session rather than pretending
        # to provide sport-specific conditioning.
        prescription = ("2-3 sets of 6-10 reps", "2-3 min rest",
                        "Submaximal effort; keep 2-3 good reps in reserve and account for sport practice")
    elif strength_goal:
        prescription = ("2-3 sets of 5-8 reps", "2-3 min rest",
                        "Use a controlled load; finish with 2-3 good reps in reserve")
    elif muscle_goal:
        prescription = (("2-3 sets of 8-12 reps", "60-120 sec rest",
                         "Moderate effort; finish with 2-3 good reps in reserve")
                        if level == "beginner" else
                        ("3-4 sets of 6-12 reps", "90-150 sec rest",
                         "Challenging but controlled; finish with 1-3 good reps in reserve"))
    elif endurance_goal:
        prescription = ("2-3 sets of 10-15 reps", "60-90 sec rest",
                        "Use a light-to-moderate load and keep every rep controlled")
    else:
        # Fat loss is not a reason by itself to prescribe very high repetitions.
        prescription = (("2-3 sets of 8-12 reps", "60-120 sec rest",
                         "Moderate effort; finish with 2-3 good reps in reserve")
                        if level == "beginner" else
                        ("3 sets of 6-12 reps", "75-120 sec rest",
                         "Moderate-to-challenging effort with clean technique"))

    full = ("Full body", ["chest", "lats", "quadriceps", "hamstrings",
                          "glutes", "shoulders", "abdominals"])
    upper = ("Upper body", ["chest", "lats", "middle back", "shoulders",
                            "biceps", "triceps"])
    lower = ("Lower body", ["quadriceps", "hamstrings", "glutes", "calves"])
    push = ("Push", ["chest", "shoulders", "triceps"])
    pull = ("Pull", ["lats", "middle back", "biceps"])
    legs = ("Legs", ["quadriceps", "hamstrings", "glutes", "calves"])
    if days <= 3:
        split = [full] * days
    elif days == 4:
        split = [upper, lower, upper, lower]
    elif days == 5:
        split = [upper, lower, full, upper, lower]
    else:
        split = [push, pull, legs, push, pull, legs]

    used_names = set()
    plan = []
    level_order = {"beginner": 0, "intermediate": 1, "advanced": 2}
    wanted_level = level_order.get(level, 0)
    for day_number, (group, muscles) in enumerate(split, 1):
        candidates = []
        for exercise in exercises:
            primary = [str(m).lower() for m in exercise.get("primaryMuscles", [])]
            if not any(m in primary for m in muscles):
                continue
            exercise_level = str(exercise.get("level", "beginner")).lower()
            exercise_level = "advanced" if exercise_level == "expert" else exercise_level
            if level_order.get(exercise_level, 0) > wanted_level:
                continue
            equipment = str(exercise.get("equipment", "")).lower()
            if equip == "home" and equipment not in ("body only", "dumbbell", "bands", "kettlebell"):
                continue
            if equip == "gym" and equipment not in ("barbell", "dumbbell", "machine", "cable", "body only", "bands"):
                continue
            # Prefer exercises matching a not-yet-covered primary muscle and
            # avoid repeating the same movement on adjacent training days.
            coverage = sum(1 for m in primary if m in muscles)
            repeated = str(exercise.get("name", "")).lower() in used_names
            candidates.append((repeated, -coverage, exercise))
        candidates.sort(key=lambda item: (item[0], item[1], str(item[2].get("name", ""))))
        chosen = []
        for repeated, _, exercise in candidates:
            if len(chosen) >= 4:
                break
            record = dict(exercise)
            record["sets_reps"], record["rest"], record["intensity"] = prescription
            chosen.append(record)
            used_names.add(str(record.get("name", "")).lower())
        plan.append({"day": day_number, "body_part": group,
                     "exercises": chosen, "sets_reps": prescription[0],
                     "rest": prescription[1], "intensity": prescription[2]})
    return plan

# PHASE 13: PERSONALIZE THE PLAN

def bmr_mifflin(age, gender, height_cm, weight_kg):
    s = 5 if gender.lower() == "male" else -161
    return 10 * weight_kg + 6.25 * height_cm - 5 * age + s

def tdee_from_bmr(bmr, activity):
    f = {"sedentary": 1.2, "light": 1.375, "moderate": 1.55,
         "very active": 1.725, "athlete": 1.9}
    return bmr * f.get(activity.lower(), 1.375)


def nutrition_targets(user, tdee):
    """Build transparent, goal-aware targets for this prototype's adult users."""
    goal = str(user.get("goal", "general fitness")).lower()
    activity = str(user.get("activity", "moderate")).lower()
    workout_days = max(0, min(int(user.get("workout_days", 0) or 0), 6))
    muscle_goal = any(g in goal for g in ("muscle", "strength", "lean muscle"))
    if any(g in goal for g in ("loss", "cut")):
        kcal = tdee - min(500.0, tdee * 0.20)
    elif muscle_goal and workout_days < 2:
        # Do not prescribe a muscle-gain surplus if the profile says there is
        # no regular resistance-training schedule.
        kcal = tdee
    elif any(g in goal for g in ("gain", "muscle", "bulk", "strength")):
        kcal = tdee + min(300.0, tdee * 0.10)
    else:
        kcal = tdee

    # Keep ordinary maintenance users distinct from resistance-training and
    # athlete profiles. Weight supplies the scale; the goal/activity supplies
    # the multiplier. This remains a heuristic, not a clinical prescription.
    if activity == "athlete" or (any(g in goal for g in ("gain", "bulk"))
                                  and (not muscle_goal or workout_days >= 2)):
        protein_per_kg = 1.6
    elif muscle_goal and workout_days >= 2:
        protein_per_kg = 1.6
    elif "endurance" in goal or activity == "very active":
        protein_per_kg = 1.4
    elif workout_days >= 3:
        protein_per_kg = 1.4
    elif any(g in goal for g in ("loss", "cut")):
        protein_per_kg = 1.2
    else:
        protein_per_kg = 1.0

    protein = protein_per_kg * float(user["weight"])
    fat = 0.25 * kcal / 9.0
    carbs = max((kcal - (protein * 4 + fat * 9)) / 4.0, 0.0)
    fiber = max(25.0, min(40.0, kcal * 0.0175))
    return {"kcal": kcal, "protein": protein, "carbs": carbs,
            "fat": fat, "fiber": fiber}

def get_user_profile():
    """Sample user (also validates input ranges)."""
    user = {
        "age": 22, "gender": "male", "height": 180, "weight": 68,
        "activity": "moderate", "goal": "muscle gain", "diet": "vegetarian",
        "body_type": "unspecified",
        "allergies": (), "preferred_foods": (), "disliked_foods": (),
        "meals": 5, "workout_days": 5,
        "experience": "beginner", "equipment": "gym",
    }
    assert user["age"] > 0
    assert 100 <= user["height"] <= 250
    assert 30 <= user["weight"] <= 300
    assert 1 <= user["meals"] <= 8
    return user


# PHASE 14: COLLECT USER DETAILS

def _ask_num(prompt, default, lo, hi, cast=float):
    """Prompt for a number in [lo,hi]. Empty input -> default; bad input retries."""
    while True:
        try:
            raw = input(f"{prompt} [{default}]: ").strip()
        except EOFError:                       # non-interactive run -> keep default
            return default
        if raw == "":
            return default
        try:
            v = cast(raw)
        except ValueError:
            print(f"    Please enter a number between {lo} and {hi}.")
            continue
        if lo <= v <= hi:
            return v
        print(f"    Out of range ({lo}-{hi}). Try again.")


def _ask_choice(prompt, options, default):
    """Prompt for one of a fixed set of options. Empty input -> default."""
    while True:
        try:
            raw = input(f"{prompt} {options} [{default}]: ").strip().lower()
        except EOFError:
            return default
        if raw == "":
            return default
        if raw in options:
            return raw
        print(f"    Choose from: {', '.join(options)}")


def input_profile():
    """Interactively collect a personalised food + workout profile.

    Determines the daily calorie/macro targets, so it asks the physical and
    lifestyle details the plan generator needs. Pressing Enter keeps the
    shown default for any field.
    """
    print("\n--- ENTER YOUR DETAILS (press Enter to keep the shown default) ---")
    age = int(_ask_num("Age (adult, years)", 22, 18, 100, int))
    gender = _ask_choice("Gender", ["male", "female"], "male")
    height = _ask_num("Height (cm)", 180, 100, 250, float)
    weight = _ask_num("Weight (kg)", 68, 30, 300, float)
    body_type = _ask_choice("Self-described body type",
                            ["unspecified", "ectomorph", "mesomorph", "endomorph"],
                            "unspecified")
    activity = _ask_choice("Activity level",
                           ["sedentary", "light", "moderate", "very active", "athlete"],
                           "moderate")
    goal = _ask_choice("Fitness goal",
                       ["weight loss", "fat loss", "muscle gain", "lean muscle",
                        "bulk", "cut", "maintenance", "general fitness",
                        "strength", "endurance"], "general fitness")
    diet = _ask_choice("Diet type", ["vegetarian", "non-vegetarian", "vegan"], "vegetarian")
    try:
        allergies_raw = input("Allergies (comma-separated, or Enter for none): ").strip()
    except EOFError:
        allergies_raw = ""
    allergies = tuple(a.strip() for a in allergies_raw.split(",") if a.strip())
    try:
        likes_raw = input("Foods you enjoy (comma-separated, or Enter for any): ").strip()
        dislikes_raw = input("Foods to avoid (comma-separated, or Enter for any): ").strip()
    except EOFError:
        likes_raw, dislikes_raw = "", ""
    preferred_foods = tuple(x.strip().lower() for x in likes_raw.split(",") if x.strip())
    disliked_foods = tuple(x.strip().lower() for x in dislikes_raw.split(",") if x.strip())
    meals = int(_ask_num("Meals per day", 5, 1, 8, int))
    days = int(_ask_num("Workout days per week (leave a recovery day)", 5, 1, 6, int))
    experience = _ask_choice("Experience level", ["beginner", "intermediate", "expert"], "beginner")
    equipment = _ask_choice("Equipment access", ["gym", "home"], "gym")

    user = {
        "age": age, "gender": gender, "height": height, "weight": weight,
        "activity": activity, "goal": goal, "diet": diet, "allergies": allergies,
        "body_type": body_type,
        "preferred_foods": preferred_foods, "disliked_foods": disliked_foods,
        "meals": meals, "workout_days": days, "experience": experience,
        "equipment": equipment,
    }
    return user


# PHASE 15: BUILD MEALS AND ESTIMATE RECIPE NUTRITION
# Gives everyday Indian foods (not just raw grains), complete prepared recipes
# (nutrition estimated by mapping recipe ingredients to IFCT foods), flexible
# 3-7 meal schedules, per-meal portions + substitutions, and macro+micro info.
# This is DETERMINISTIC content-based logic (like BMR/macro splits) — NOT trained
# ML: the recipe dataset has no labelled nutrition, so we sum mapped-ingredient
# nutrients. That separation is documented honestly.

RECIPE_CSV = os.path.join(ROOT, "data", "raw", "food", "indian_recipes", "IndianFoodDatasetCSV.csv")

# common everyday Indian ingredient phrase -> a real IFCT food name
INGREDIENT_MAP = {
    "rice flakes": "Rice, flakes", "poha": "Rice, flakes", "rice": "Rice, raw, milled",
    "puffed rice": "Rice, puffed", "atta": "Wheat flour, atta", "wheat flour": "Wheat flour, atta",
    "maida": "Wheat flour, refined", "chana dal": "Bengal gram, dal", "bengal gram": "Bengal gram, dal",
    "besan": "Bengal gram, dal", "gram flour": "Bengal gram, dal", "toor dal": "Red gram, dal",
    "tur dal": "Red gram, dal", "red gram": "Red gram, dal", "dal": "Red gram, dal",
    "urad": "Black gram, dal", "black gram": "Black gram, dal",
    "moong dal": "Green gram, dal", "moong": "Green gram, dal",
    "green gram": "Green gram, dal", "lentil": "Lentil, whole, brown", "milk": "Milk, whole, Cow",
    "curd": "Milk, whole, Cow", "yoghurt": "Milk, whole, Cow", "yogurt": "Milk, whole, Cow",
    "paneer": "Paneer", "ghee": "Ghee", "banana": "Banana, ripe, robusta",
    "mango": "Mango, ripe, totapari", "apple": "Apple, big",
    "onion": "Onion, big", "tomato": "Tomato, ripe, local", "potato": "Potato, red skin",
    "pumpkin": "Pumpkin, orange, round", "spinach": "Spinach", "palak": "Spinach",
    "cauliflower": "Cauliflower", "gobi": "Cauliflower", "carrot": "Carrot, orange",
    "brinjal": "Brinjal 1", "capsicum": "Capsicum, green", "coconut": "Coconut, kernel, fresh",
    "almond": "Almond", "linseed": "Linseeds", "flax": "Linseeds", "walnut": "Walnut",
    "cashew": "Cashew nut", "turmeric": "Turmeric powder", "cumin": "Cumin seeds",
    "jeera": "Cumin seeds", "coriander": "Coriander leaves", "jaggery": "Jaggery, cane",
    "oil": "Groundnut oil", "butter": "Milk, whole, Cow", "cheese": "Milk, whole, Cow",
    "egg": "Egg, poultry, whole, boiled",
}
_TRUE_MEAT = ("mutton", "meat", "pork", "chicken")
_TRUE_FISH = ("fish", "sardine", "rohu", "catla", "mackerel", "prawn")
_TRUE_EGG = ("egg",)
_TRUE_DAIRY = ("milk", "paneer", "ghee", "curd", "yoghurt", "yogurt", "cheese", "butter")

# everyday catalogue: name -> (category, IFCT name, portion grams, substitute option)
# ---------------------------------------------------------------- catalog ---
# Everyday Indian foods, each tagged with the meal slots it *realistically*
# belongs to (breakfast / lunch / dinner / snack / bedtime). Every entry is a
# real IFCT-2017 food (honest nutrition), with a sensible everyday portion. Only
# a food marked for a meal can be chosen for that meal, and items rotate so no
# single food dominates the day (no carrot in every meal).
# Tuple: (name, meal_tags, category, ifct_name, portion_g, substitute)
#
# Meal logic (from nutrition practice for a typical Indian day):
#   breakfast -> light, quick energy: poha / upma / idli / milk / fruit
#   lunch     -> the day's main meal: rice-or-roti + dal/curry + cooked sabzi + salad
#   dinner    -> lighter & easy to digest: roti / parboiled rice + light dal + soft veg
#   snack     -> tiny: fruit / roasted chana / nuts / sprouts
#   bedtime   -> just a warm glass of milk
NUTRITIONIST_CATALOG = [
    # --- STAPLES (grains — the energy base) ---
    # expansion = cooked_weight / dry_IFCT_weight.  Nutrients are computed from the
    # IFCT per-100g (raw/dry) value scaled to the DRY EQUIVALENT of the cooked
    # serving, so calories match what a person actually eats.
    ("Steamed rice", ("lunch", "dinner"), "staple", "Rice, raw, milled", 180, "Parboiled rice", 2.5, "plant"),
    ("Parboiled rice", ("lunch", "dinner"), "staple", "Rice, parboiled, milled", 180, "Steamed rice", 2.5, "plant"),
    ("Whole-wheat roti", ("breakfast", "lunch", "dinner"), "staple", "Wheat flour, atta", 80, "Paratha (small)", 1.33, "plant"),
    ("Poha (rice flakes)", ("breakfast", "snack"), "staple", "Rice, flakes", 120, "Rava upma", 2.0, "plant"),
    ("Rava upma (sooji)", ("breakfast", "snack"), "staple", "Wheat, semolina", 140, "Poha", 2.5, "plant"),
    ("Idli / steamed rice cake", ("breakfast", "snack"), "staple", "Rice, parboiled, milled", 90, "Dosa", 2.5, "plant"),
    ("Ragi porridge", ("breakfast",), "staple", "Ragi", 240, "Jowar / bajra porridge", 4.0, "plant"),
    ("Brown rice", ("lunch", "dinner"), "staple", "Rice, raw, brown", 180, "Steamed rice", 2.5, "plant"),
    ("Sweet potato", ("snack", "dinner"), "staple", "Sweet potato, brown skin", 150, "Boiled potato", 1.0, "plant"),
    # --- PROTEINS (dal & beans = dry→cooked; soya/paneer/egg/meat/fish as-is) ---
    # Dal triples in weight when cooked (absorbs water + gravy). A realistic
    # single-person serving is 180-200g cooked, NOT 70g dry.  Soya bean is the
    # complete-plant-protein workhorse for veg/vegan (35g protein/100g dry).
    # Meat/fish/egg are tagged for the diets that permit them (base field).
    ("Toor dal (red gram)", ("lunch", "dinner"), "protein", "Red gram, dal", 190, "Masoor dal / chana dal", 3.0, "plant"),
    ("Chana dal (bengal gram)", ("lunch", "dinner"), "protein", "Bengal gram, dal", 190, "Toor dal / paneer", 3.0, "plant"),
    ("Moong dal (green gram)", ("lunch", "dinner"), "protein", "Green gram, dal", 190, "Masoor dal (lighter)", 3.0, "plant"),
    ("Moong dal chilla", ("breakfast",), "protein", "Green gram, dal", 120, "Besan chilla / egg", 2.5, "plant"),
    ("Masoor dal (red lentil)", ("dinner",), "protein", "Lentil, dal", 180, "Moong dal (lighter)", 3.0, "plant"),
    ("Rajma (kidney bean curry)", ("lunch",), "protein", "Rajmah, red", 200, "Chole / kadhi", 3.0, "plant"),
    ("Soya bean curry (whole)", ("lunch", "dinner"), "protein", "Soya bean, brown", 150, "Toor dal / sprouts", 3.0, "plant"),
    ("Roasted chana (bengal gram)", ("snack",), "protein", "Bengal gram, whole", 35, "Roasted chickpeas", 1.0, "plant"),
    ("Sprouted moong", ("snack", "lunch"), "protein", "Green gram, whole", 100, "Roasted chana / sprouts salad", 2.0, "plant"),
    ("Paneer", ("breakfast", "lunch", "dinner"), "protein", "Paneer", 100, "Toor dal / chana dal / soya bean curry", 1.0, "dairy"),
    ("Boiled egg", ("breakfast", "dinner"), "protein", "Egg, poultry, whole, boiled", 100, "Paneer / dal", 1.0, "egg"),
    ("Chicken breast (grilled)", ("lunch", "dinner"), "protein", "Chicken, poultry, breast, skinless", 120, "Egg / fish", 1.0, "meat"),
    ("Rohu (fish curry)", ("lunch", "dinner"), "protein", "Rohu", 150, "Mackerel / egg", 1.0, "fish"),
    ("Mackerel (fish)", ("lunch", "dinner"), "protein", "Mackerel", 120, "Rohu / sardine", 1.0, "fish"),
    # --- DAIRY ---
    ("Milk (cow)", ("breakfast", "snack", "bedtime"), "dairy", "Milk, whole, cow", 200, "Curd / buttermilk (swap dairy)", 1.0, "dairy"),
    # --- VEGETABLES (cooked sabzi / raw salad) ---
    # IFCT values are per 100g raw vegetable; expansion=1.0 treats the portion
    # as the raw-equivalent amount (conservative: slight calorie undercount vs
    # actual cooked sabzi with oil, which is honest).
    ("Spinach (palak) sabzi", ("lunch", "dinner"), "vegetable", "Spinach", 130, "Methi / cauliflower", 1.0, "plant"),
    ("Cauliflower (gobi) sabzi", ("lunch", "dinner"), "vegetable", "Cauliflower", 130, "Cabbage / broccoli", 1.0, "plant"),
    ("Brinjal (baingan) bharta", ("lunch", "dinner"), "vegetable", "Brinjal 1", 130, "Capsicum sabzi", 1.0, "plant"),
    ("Ladies finger (bhindi) sabzi", ("lunch", "dinner"), "vegetable", "Ladies finger", 120, "Beans sabzi", 1.0, "plant"),
    ("Capsicum sabzi", ("lunch", "dinner"), "vegetable", "Capsicum, green", 100, "Brinjal bharta", 1.0, "plant"),
    ("Bottle gourd (lauki) sabzi", ("dinner",), "vegetable", "Bottle gourd, elongate, pale green", 150, "Pumpkin sabzi", 1.0, "plant"),
    ("Pumpkin sabzi", ("dinner",), "vegetable", "Pumpkin, orange, round", 130, "Lauki sabzi", 1.0, "plant"),
    ("Zucchini sabzi", ("dinner",), "vegetable", "Zucchini, green", 120, "Pumpkin sabzi", 1.0, "plant"),
    ("Fenugreek (methi) sabzi", ("lunch", "dinner"), "vegetable", "Fenugreek leaves", 90, "Spinach sabzi", 1.0, "plant"),
    ("Beetroot salad", ("lunch", "dinner"), "vegetable", "Beetroot", 100, "Carrot salad", 1.0, "plant"),
    ("Tomato (ripe)", ("lunch", "dinner"), "vegetable", "Tomato, ripe, local", 100, "Cucumber / onion salad", 1.0, "plant"),
    ("Cucumber salad", ("lunch", "snack"), "vegetable", "Cucumber, green, elongate", 100, "Carrot / onion salad", 1.0, "plant"),
    ("Carrot salad", ("lunch", "snack"), "vegetable", "Carrot, orange", 100, "Beetroot / cucumber salad", 1.0, "plant"),
    # --- FRUIT (whole fruit, as-is portions) ---
    ("Banana", ("breakfast", "snack"), "fruit", "Banana, ripe, robusta", 120, "Apple / papaya", 1.0, "plant"),
    ("Apple", ("breakfast", "snack"), "fruit", "Apple, big", 150, "Banana / guava", 1.0, "plant"),
    ("Papaya", ("breakfast", "snack"), "fruit", "Papaya, ripe", 200, "Orange / mosambi", 1.0, "plant"),
    ("Mosambi (sweet lime)", ("breakfast", "snack"), "fruit", "Orange, pulp", 150, "Guava (rich in Vit C)", 1.0, "plant"),
    ("Guava", ("snack",), "fruit", "Guava, white flesh", 120, "Mosambi / orange", 1.0, "plant"),
    ("Pomegranate", ("snack",), "fruit", "Pomegranate, maroon seeds", 120, "Grapes / orange", 1.0, "plant"),
    ("Grapes", ("snack",), "fruit", "Grapes, seedless, round, green", 120, "Pomegranate / orange", 1.0, "plant"),
    # --- MICRO-BOOSTERS (seeds & nuts — concentrated Fe/Ca, eaten as-is) ---
    ("Almonds", ("breakfast", "snack"), "booster", "Almond", 15, "Walnuts", 1.0, "plant"),
    ("Walnuts", ("breakfast", "snack"), "booster", "Walnut", 15, "Almonds", 1.0, "plant"),
    ("Pistachios", ("snack",), "booster", "Pistachio nuts", 20, "Almonds / walnuts", 1.0, "plant"),
    ("Roasted groundnuts", ("snack",), "booster", "Ground nut", 25, "Roasted chana", 1.0, "plant"),
]
# Catalog layout: (name, meal_tags, category, ifct_name, portion_eaten_g,
#                   substitute, expansion, base).
# * portion_eaten_g = realistic as-eaten single-person serving (cooked weight
#   for staples/dal, raw weight for produce/nuts/paneer/egg/meat/fish).
# * expansion = cooked_weight / dry_weight  (1.0 for as-is foods).
#   Nutrients are computed as: IFCT_per_100g × (portion_eaten / expansion) / 100.
# * base = plant/dairy/egg/fish/meat -> decides which diets may have this food
#   (see _BASE_ALLOWED / _fits_diet_food).  Consistent with phase_10_food_recommender.
# Every ifct_name below is verified against the IFCT-2017 index so _cat_row
# never silently misses.  Category: staple / protein / dairy / vegetable /
# fruit / booster.

# Per-meal calorie shares of the day so lunch is the main meal and dinner is light.
MEAL_BUDGET = {
    "Breakfast": 0.24, "Morning snack": 0.10, "Lunch": 0.32,
    "Snack": 0.09, "Evening snack": 0.10, "Dinner": 0.23, "Bedtime": 0.05,
}

# Category template per meal tag -> build a realistic plate (order matters:
# first = main, drawn to fit the remaining meal calorie budget).
MEAL_BUILD = {
    "breakfast": ["staple", "protein", "fruit"],
    "lunch":     ["staple", "protein", "vegetable", "vegetable"],
    "dinner":    ["staple", "protein", "vegetable"],
    "snack":     ["fruit", "booster"],
    "bedtime":   ["dairy"],
}
PORTION_RANGES = {
    "staple": (50.0, 300.0), "protein": (60.0, 250.0),
    "dairy": (100.0, 250.0), "vegetable": (75.0, 150.0),
    "fruit": (75.0, 200.0), "booster": (8.0, 30.0),
}
FOOD_PORTION_RANGES = {
    "sweet potato": (100.0, 200.0),
    "paneer": (60.0, 120.0),
    "boiled egg": (50.0, 100.0),
    "chicken breast (grilled)": (100.0, 180.0),
    "rohu (fish curry)": (100.0, 180.0),
    "mackerel (fish)": (100.0, 160.0),
    "soya bean curry (whole)": (100.0, 150.0),
    "toor dal (red gram)": (150.0, 220.0),
    "chana dal (bengal gram)": (150.0, 220.0),
    "moong dal (green gram)": (150.0, 220.0),
    "masoor dal (red lentil)": (150.0, 220.0),
    "rajma (kidney bean curry)": (150.0, 220.0),
    "moong dal chilla": (100.0, 180.0),
    "sprouted moong": (75.0, 150.0),
    "roasted chana (bengal gram)": (25.0, 40.0),
}


def _portion_bounds(item):
    return FOOD_PORTION_RANGES.get(
        str(item[0]).strip().lower(), PORTION_RANGES.get(item[2], (20.0, 250.0)))


def _staple_family(name):
    n = str(name).lower()
    if "rice" in n:
        return "rice"
    if "roti" in n or "paratha" in n:
        return "wheat_flatbread"
    if "sweet potato" in n:
        return "root"
    if any(x in n for x in ("poha", "upma", "idli", "ragi")):
        return "breakfast_grain"
    return n


def _portion_candidate_grams(food):
    """Candidate practical serving sizes, stepped in 5 g increments."""
    item = next((x for x in NUTRITIONIST_CATALOG if x[0] == food.get("name")), None)
    if item is None:
        return [int(food.get("portion_g", 0) or 0)]
    low, high = _portion_bounds(item)
    values = set(range(int(math.ceil(low / 5) * 5), int(high) + 1, 5))
    values.update((int(round(low)), int(round(high)), int(round(item[4])),
                   int(food.get("portion_g", 0) or 0)))
    return sorted(g for g in values if low <= g <= high)


def _optimize_portions(plates, targets, meal_shares):
    """Hand-written bounded coordinate search for daily macros and meal shares."""
    slots = [(mi, food) for mi, meal in enumerate(plates)
             for food in meal.get("plate", [])]
    if not slots:
        return
    target = {k: float((targets or {}).get(k, 0) or 0)
              for k in ("kcal", "protein", "carbs", "fat", "fiber")}

    def score():
        totals = {k: 0.0 for k in target}
        meal_kcals = [0.0 for _ in plates]
        for mi, food in slots:
            for key in totals:
                totals[key] += float(food.get(key, 0) or 0)
            meal_kcals[mi] += float(food.get("kcal", 0) or 0)
        weights = {"kcal": 4.0, "protein": 2.5, "carbs": 0.8,
                   "fat": 0.8, "fiber": 1.0}
        loss = 0.0
        for key, wanted in target.items():
            if wanted <= 0:
                continue
            # Fiber is a minimum; surplus fiber should not shrink whole-food portions.
            error = max(wanted - totals[key], 0.0) if key == "fiber" else abs(totals[key] - wanted)
            loss += weights[key] * (error / max(wanted, 20.0)) ** 2
        daily_kcal = max(target["kcal"], 1.0)
        for i, actual in enumerate(meal_kcals):
            wanted = daily_kcal * meal_shares[i]
            loss += 1.1 * ((actual - wanted) / max(wanted, 80.0)) ** 2
        return loss

    for _pass in range(4):
        changed = False
        for _mi, food in slots:
            original = max(int(food.get("portion_g", 0) or 0), 1)
            best_g, best_score = original, score()
            base = {k: float(food.get(k, 0) or 0) for k in
                    ("kcal", "protein", "carbs", "fat", "fiber", "fe", "ca", "vitc",
                     "p", "vitd", "vite", "mg", "mn", "zn", "k", "na", "se", "cu")}
            for grams in _portion_candidate_grams(food):
                if grams == original:
                    continue
                ratio = grams / original
                for key, value in base.items():
                    digits = (0 if key in ("kcal", "ca") else
                              3 if key in ("mn", "se", "cu") else
                              2 if key in ("vitd", "vite") else 1)
                    food[key] = round(value * ratio, digits)
                food["portion_g"] = grams
                candidate_score = score()
                if candidate_score + 1e-9 < best_score:
                    best_g, best_score = grams, candidate_score
            ratio = best_g / original
            for key, value in base.items():
                digits = (0 if key in ("kcal", "ca") else
                          3 if key in ("mn", "se", "cu") else
                          2 if key in ("vitd", "vite") else 1)
                food[key] = round(value * ratio, digits)
            food["portion_g"] = best_g
            changed = changed or best_g != original
        if not changed:
            break


# Map a meal label to its "tag" (the meal-time bucket foods are tagged with).
def _meal_tag(label):
    l = str(label or "").lower()
    if "bedtime" in l:
        return "bedtime"
    if "breakfast" in l:
        return "breakfast"
    if "snack" in l or "brunch" in l:
        return "snack"
    if "lunch" in l:
        return "lunch"
    return "dinner"   # dinner & anything else -> dinner

_NUTROWS_CACHE = {}


def _cat_row(df, ifct_name):
    """Return nutrient row for an IFCT food by case-insensitive start/substring match."""
    if ifct_name in _NUTROWS_CACHE:
        return _NUTROWS_CACHE[ifct_name]
    nm = df["name"].astype(str).str.strip()
    row = None
    hit = nm[nm == ifct_name]
    if len(hit) == 0:
        hit = nm[nm.str.startswith(ifct_name + ",")]
    if len(hit) == 0:
        hit = nm[nm.str.contains(ifct_name, case=False, na=False)]
    if len(hit) > 0:
        idx = hit.index[0]
        r = df.loc[idx]
        raw_kcal = r.get("enerc_kcal")
        if raw_kcal is None or (isinstance(raw_kcal, float) and (math.isnan(raw_kcal) or raw_kcal == 0)):
            enerc = float(r.get("enerc", 0) or 0)
            kcal_val = enerc / 4.184 if enerc > 0 else 0.0
        else:
            kcal_val = float(raw_kcal)
        row = {"kcal": kcal_val,
               "protein": float(r.get("protcnt", 0) or 0),
               "carbs": float(r.get("choavldf", 0) or 0),
               "fat": float(r.get("fatce", 0) or 0),
               "fiber": float(r.get("fibtg", 0) or 0),
               # IFCT stores micronutrients as g/100g -> present as mg (x1000)
               "fe": float(r.get("fe", 0) or 0) * 1000,
               "ca": float(r.get("ca", 0) or 0) * 1000,
               "vitc": float(r.get("vitc", 0) or 0) * 1000,
               "vitd": float(r.get("vitd", 0) or 0) * 1000000,
               "vite": float(r.get("vite", 0) or 0) * 1000,
               "mg": float(r.get("mg", 0) or 0) * 1000,
               "mn": float(r.get("mn", 0) or 0) * 1000,
               "zn": float(r.get("zn", 0) or 0) * 1000,
               "k": float(r.get("k", 0) or 0) * 1000,
               "na": float(r.get("na", 0) or 0) * 1000,
               "p": float(r.get("p", 0) or 0) * 1000,
               "se": float(r.get("se", 0) or 0) * 1000000,
               "cu": float(r.get("cu", 0) or 0) * 1000}
    _NUTROWS_CACHE[ifct_name] = row
    return row


def _nutr_from_row(row, grams):
    f = grams / 100.0
    return {k: (v * f if k != "kcal" else v * f) for k, v in row.items()}


def _item_nutrients(item, df):
    """Compute nutrients for a catalog item at its as-eaten portion.

    `item` is a 7-field catalog tuple: (name, tags, cat, ifct, portion_eaten_g,
    substitute, expansion).

    For items where IFCT stores raw/dry values (rice, dal, atta, semolina, ragi,
    flakes) the expansion factor converts the as-eaten cooked weight back to the
    dry-equivalent weight before scaling nutrients.  For as-is foods (paneer,
    fruit, milk, nuts, egg, vegetables) expansion = 1.0 so the math is simply
    per_100g × portion / 100.

    Returns a nutrient dict (same keys as _nutr_from_row).
    """
    row = _cat_row(df, item[3])
    if row is None:
        return {k: 0.0 for k in ("kcal", "protein", "carbs", "fat", "fiber",
                                   "fe", "ca", "vitc", "vitd", "vite", "mg",
                                   "mn", "zn", "k", "na", "p", "se", "cu")}
    portion = item[4]   # as-eaten grams
    exp = item[6]       # cooked/dry expansion factor (1.0 for as-is foods)
    dry_equiv = portion / exp
    nutrients = _nutr_from_row(row, dry_equiv)
    name = str(item[0]).lower()
    # The IFCT entries are ingredient/raw values. Add a modest stated cooking
    # oil allowance to dishes normally cooked with oil; salads and plain rice,
    # roti, fruit, and boiled eggs remain un-oiled.
    oil_g = 0.0
    if item[2] == "vegetable" and "salad" not in name:
        oil_g = 4.0
    elif item[2] == "staple" and any(x in name for x in ("poha", "upma")):
        oil_g = 4.0
    elif item[2] == "protein" and any(x in name for x in ("curry", "chilla", "paneer")):
        oil_g = 4.0
    nutrients["kcal"] += oil_g * 9.0
    nutrients["fat"] += oil_g
    return nutrients


def _micro_reference(user, targets):
    """Adult ICMR-NIN reference values; these are references, not safety limits."""
    female = str(user.get("gender", "male")).lower() == "female"
    # The published adult table gives 19 mg for men and 29 mg for women.
    # Do not incorrectly apply an 8 mg value to every adult over age 50.
    iron = 29 if female else 19
    vitamin_c = 65 if female else 80
    magnesium = 370 if female else 440
    zinc = 13 if female else 17
    return {"fe": iron, "ca": 1000, "vitc": vitamin_c,
            "vitd": 15, "mg": magnesium, "zn": zinc, "p": 1000}


def _list_recipes(df_recipe):
    """Lazily load + cache the recipe frames (ingredients, servings, diet)."""
    if "_RECIPES" in globals():
        return globals()["_RECIPES"]
    rd = {}
    if os.path.exists(RECIPE_CSV):
        import pandas as _pd
        fr = _pd.read_csv(RECIPE_CSV, usecols=["RecipeName", "Ingredients", "Servings", "Diet"])
        fr = fr.dropna(subset=["Ingredients", "RecipeName"])
        rd["df"] = fr
    globals()["_RECIPES"] = rd
    return rd


def estimate_recipe_nutrition(ingredients, servings, df):
    """Estimate a dish's per-serving macro+micro by mapping its ingredient phrases
    (split on commas) to IFCT foods. Approximation: each matched phrase ~ one
    portion (default 40 g unless a number+unit is parsed). Marks coverage."""
    import re
    parts = [p.strip() for p in str(ingredients).split(",") if p.strip()]
    tot = {"kcal": 0, "protein": 0, "carbs": 0, "fat": 0, "fiber": 0,
           "fe": 0, "ca": 0, "vitc": 0, "p": 0}
    matched = 0
    used_foods = []
    for raw in parts:
        if "to taste" in raw or raw.lower() in ("salt", "water"):
            matched += 1
            continue
        m = re.match(r"^\s*([\d.]+)\s*(\w+)?\s+(.*)$", raw)
        qty, unit, foodtxt = (float(m.group(1)), m.group(2), m.group(3)) if m else (1.0, None, raw)
        grams = _estimate_grams(qty, unit)
        key = foodtxt.strip().lower()
        matches = [(len(phrase), ifct_name) for phrase, ifct_name in INGREDIENT_MAP.items()
                   if phrase.lower() in key]
        target = max(matches, default=(0, None))[1]
        if target and "egg" in key:
            # Do not silently count an unmatchable egg as rice.
            target = "Egg, poultry, whole, boiled" if _cat_row(
                df, "Egg, poultry, whole, boiled") is not None else None
        if target:
            row = _cat_row(df, target)
            if row is not None:
                sub = _nutr_from_row(row, grams * 0.4)  # map grams->IFCT-per-100g scaling
                for k in tot:
                    tot[k] += sub[k]
                used_foods.append(target)
                matched += 1
        coverage = matched / max(len(parts), 1)
    return rate_ratio(tot, servings, coverage, used_foods)

def rate_ratio(tot, servings, coverage, used_foods):
    """Scale summed ingredient nutrients to per-serving."""
    s = max(int(servings or 1), 1)
    out = {k: v / s for k, v in tot.items()}
    return {"per_serve": out, "servings": s, "coverage": coverage,
            "matched_foods": used_foods}


def _estimate_grams(qty, unit):
    u = (unit or "").lower()
    if u in ("g", "gm", "grams", "ml", "kg") :
        mult = 1000 if u == "kg" else 1
        return qty * mult
    if u in ("tablespoon", "tbsp", "tablespoons"):
        return qty * 12
    if u in ("teaspoon", "tsp", "teaspoons"):
        return qty * 4
    if u in ("cup", "cups"):
        return qty * 160
    if u in ("number", "nos", ""):
        return qty * 50 if u else 40
    return 40

MEAL_LABELS = {
    1: ["Meal"], 2: ["Lunch", "Dinner"],
    3: ["Breakfast", "Lunch", "Dinner"],
    4: ["Breakfast", "Lunch", "Snack", "Dinner"],
    5: ["Breakfast", "Brunch", "Lunch", "Snack", "Dinner"],
    6: ["Breakfast", "Morning snack", "Lunch", "Evening snack", "Dinner", "Bedtime"],
    7: ["Breakfast", "Morning snack", "Lunch", "Snack", "Evening snack", "Dinner", "Bedtime"],
    8: ["Breakfast", "Morning snack", "Brunch", "Lunch", "Afternoon snack", "Evening snack", "Dinner", "Bedtime"],
}


def meal_labels(n):
    n = int(n or 3)
    if n in MEAL_LABELS:
        return MEAL_LABELS[n]
    return [f"Meal {i + 1}" for i in range(max(1, min(n, 8)))]


# PHASE 16: DIET RULES AND FOOD FILTERS
# Keep diet rules consistent in both meal-planning methods.
# vegan       -> plant foods only
# veg         -> plant foods and dairy
# eggetarian  -> plant foods, dairy and eggs
# fishetarian -> plant foods, dairy, eggs and fish
# nonveg      -> all food groups
_BASE_ALLOWED = {
    "vegan":       {"plant"},
    "veg":         {"plant", "dairy"},
    "eggetarian":  {"plant", "dairy", "egg"},
    "fishetarian": {"plant", "dairy", "egg", "fish"},
    "nonveg":      {"plant", "dairy", "egg", "fish", "meat"},
}

_ALLERGEN_GROUPS = {
    "peanut": ("peanut", "groundnut", "ground nut"),
    "soy": ("soy", "soya"),
    "dairy": ("dairy", "milk", "paneer", "cheese", "curd", "yoghurt",
              "yogurt", "butter", "ghee", "cream"),
    "milk": ("dairy", "milk", "paneer", "cheese", "curd", "yoghurt",
             "yogurt", "butter", "ghee", "cream"),
    "gluten": ("gluten", "wheat", "atta", "roti", "semolina"),
    "tree nut": ("almond", "walnut", "pistachio", "cashew", "hazelnut"),
    "nuts": ("almond", "walnut", "pistachio", "cashew", "hazelnut",
             "groundnut", "ground nut"),
    "egg": ("egg",),
    "fish": ("fish", "rohu", "mackerel", "sardine", "catla"),
    "shellfish": ("prawn", "shrimp", "crab", "lobster", "shellfish"),
}


def _allergy_text_blocked(searchable, allergy_terms):
    """Match common allergen names against a food/recipe description."""
    searchable = str(searchable or "").lower()
    for raw_term in allergy_terms:
        term = str(raw_term).strip().lower()
        term = term.replace("allergy", "").replace("allergic to", "")
        term = term.replace("intolerance", "").replace("intolerant to", "").strip()
        aliases = None
        for group, group_aliases in _ALLERGEN_GROUPS.items():
            if group in term or any(alias in term for alias in group_aliases):
                aliases = group_aliases
                break
        aliases = aliases or (term,)
        if any(alias in searchable for alias in aliases if alias):
            return True
    return False


def _allergy_blocked(food, allergy_terms):
    """Match common allergen names against food names, ingredients and base tags."""
    searchable = " ".join(str(x or "") for x in (food[0], food[3], food[7]))
    return _allergy_text_blocked(searchable, allergy_terms)


def normalize_diet(diet):
    """Map any user-supplied diet string to one of our 5 canonical values."""
    d = (diet or "").lower()
    if "vegan" in d:
        return "vegan"
    if "nonveg" in d or "non-veg" in d or "non vegetarian" in d or "non-vegetarian" in d or d.startswith("non"):
        return "nonveg"
    if "eggetarian" in d or "ovo" in d:
        return "eggetarian"
    if "fishetarian" in d or "pesc" in d or "fish" in d:
        return "fishetarian"
    if "veget" in d or "veg" in d or d == "":
        return "veg"
    return "nonveg"


def _fits_diet_food(food, diet):
    """food = catalog tuple (name, tags, category, ifct, portion_eaten, substitute,
    expansion, base).  The 8th field `base` says what animal product (if any) the
    food contains; return True iff that base is allowed for the given diet."""
    allowed = _BASE_ALLOWED.get(normalize_diet(diet), _BASE_ALLOWED["nonveg"])
    return food[7] in allowed


def _diet_signature(diet):
    """Catalog proteins that CHARACTERISE a diet, so its plan visibly reflects it.
    Nearest-kcal solo selection otherwise always lands on dal/paneer — every diet
    would look vegetarian.  Forcing these guarantees, e.g., egg for an eggetarian,
    chicken + fish for a non-veggie, soya for a vegan.
    """
    d = normalize_diet(diet)
    want = {
        "veg":         ["Paneer", "Soya bean curry (whole)"],
        "vegan":       ["Soya bean curry (whole)"],
        "eggetarian":  ["Boiled egg"],
        "fishetarian": ["Rohu (fish curry)"],
        "nonveg":      ["Chicken breast (grilled)", "Rohu (fish curry)"],
    }.get(d, [])
    by_name = {c[0]: c for c in NUTRITIONIST_CATALOG}
    return [by_name[n] for n in want if n in by_name]


def _filter_diet(df, diet):
    """Diet-filter an IFCT dataframe, honouring the dataset's OWN `tags` taxonomy
    (each row carries vegetarian/eggetarian/fishetarian/nonveg/veg tokens).

    This is the dataframe twin of `_fits_diet_food` used by the food recommender so that the
    main meal plan and the nutritionist view agree on every diet.  `veg` keeps
    dairy but drops egg/fish/meat; `vegan` additionally drops all dairy.
    Returns a filtered copy WITHOUT resetting the index (exclude_ids rely on it).
    """
    d = normalize_diet(diet)
    if d == "nonveg":
        return df
    toks = {"vegetarian", "veg"}                      # base: lacto-vegetarian
    if d == "eggetarian":
        toks.add("eggetarian")
    if d == "fishetarian":
        toks.add("eggetarian"); toks.add("fishetarian")
    tags = df["tags"].fillna("").astype(str)
    keep = tags.apply(lambda t: any(x in t.split() for x in toks))
    out = df[keep]
    if d == "vegan":                                  # plant-only: drop dairy by name
        nm = out["name"].astype(str).str.lower()
        out = out[~nm.str.contains(
            r"milk|ghee|paneer|cheese|butter|curd|yoghurt|yogurt|cream", regex=True)]
    return out


def routine_meal_plan(n):
    """Return positive calorie shares for every requested meal (1..8)."""
    n = max(1, min(int(n or 5), 8))
    # Weights map to the requested number of meals; no requested slot receives 0 kcal.
    weights = {
        1: [1.0],
        2: [0.55, 0.45],
        3: [0.30, 0.40, 0.30],
        4: [0.25, 0.35, 0.15, 0.25],
        5: [0.24, 0.12, 0.32, 0.10, 0.22],
        6: [0.22, 0.10, 0.28, 0.10, 0.22, 0.08],
        7: [0.20, 0.08, 0.12, 0.27, 0.08, 0.20, 0.05],
        8: [0.18, 0.07, 0.10, 0.25, 0.08, 0.08, 0.19, 0.05],
    }[n]
    total = sum(weights)
    return [w / total for w in weights]


def build_nutritionist(df, user, targets, meals_count, diet, seed=None):
    """Build profile-responsive meal plates with diet/allergy filters and scaled portions.

    The profile signature changes candidate ranking for different users while the
    macro target, diet and meal count directly influence selection and quantities.
    This is a heuristic food planner, not a medical-grade optimizer.
    """
    import hashlib
    meals_count = max(1, min(int(meals_count or 5), 8))
    diet = normalize_diet(diet or user.get("diet", "vegetarian"))
    pct = routine_meal_plan(meals_count)
    labels = meal_labels(meals_count)
    allergies = user.get("allergies") or []
    if isinstance(allergies, str):
        allergies = [x.strip() for x in allergies.split(",") if x.strip()]
    allergy_terms = [str(a).strip().lower() for a in allergies if str(a).strip()]
    preferred = user.get("preferred_foods") or []
    disliked = user.get("disliked_foods") or []
    if isinstance(preferred, str):
        preferred = [x.strip() for x in preferred.split(",") if x.strip()]
    if isinstance(disliked, str):
        disliked = [x.strip() for x in disliked.split(",") if x.strip()]
    preferred = [str(x).strip().lower() for x in preferred if str(x).strip()]
    disliked = [str(x).strip().lower() for x in disliked if str(x).strip()]
    # A deterministic per-profile seed avoids identical menus for all profiles,
    # while the same profile can still reproduce its plan.
    profile_key = "|".join(str(user.get(k, "")) for k in
                            ("age", "gender", "height", "weight", "activity", "goal",
                             "diet", "meals", "allergies",
                             "preferred_foods", "disliked_foods"))
    profile_seed = int(hashlib.sha256(profile_key.encode("utf-8")).hexdigest()[:8], 16)
    if seed is not None:
        profile_seed ^= int(seed)
    used = set()
    used_recipes = set()
    recipe_rows = _list_recipes(df).get("df")
    plates = []
    daily_micro = {k: 0.0 for k in (
        "kcal", "protein", "carbs", "fat", "fiber", "fe", "ca", "vitc",
        "vitd", "vite", "mg", "mn", "zn", "k", "na", "p", "se", "cu")}
    calorie_target = float((targets or {}).get("kcal", 2000) or 2000)
    protein_target = float((targets or {}).get("protein", 0) or 0)

    for i, label in enumerate(labels):
        budget = max(80.0, calorie_target * pct[i])
        tag = _meal_tag(label)
        cats = list(MEAL_BUILD.get(tag, ["staple", "protein", "vegetable"]))
        # Give additional requested meals meaningful content instead of empty 7th/8th slots.
        if not cats:
            cats = ["fruit", "protein"] if "snack" in label.lower() else ["staple", "protein", "vegetable"]
        # Add another staple for larger energy needs rather than scaling fruit,
        # oil, or legumes into impractical portions.
        if budget >= 650 and tag == "breakfast":
            cats.append("dairy")
        elif budget >= 260 and tag == "snack":
            cats = ["staple", "dairy", "fruit"]
        elif budget >= 850 and tag in ("lunch", "dinner"):
            # High energy targets can need an additional grain serving. Keep it
            # as a separate practical item (e.g. rice + roti) so optimizer
            # portions remain bounded instead of inflating one food endlessly.
            cats.append("staple")
        # rotate meal composition slightly per meal and user
        rot = (i + profile_seed % max(1, len(cats))) % len(cats)
        cats = cats[rot:] + cats[:rot]
        selected = []
        meal_kcal = 0.0

        def allergy_ok(item):
            searchable = (str(item[0]) + " " + str(item[3])).lower()
            return (not _allergy_blocked(item, allergy_terms)
                    and not any(term in searchable for term in disliked))

        for cat_index, category in enumerate(cats):
            candidates = [c for c in NUTRITIONIST_CATALOG
                          if (c[0] not in used or c[2] == "staple")
                          and all(c[0] != f.get("name") for f in selected)
                          and _fits_diet_food(c, diet)
                          and (category == c[2])
                          and (tag in c[1] or c[2] == "booster")
                          and allergy_ok(c)]
            if category == "staple":
                fresh = [c for c in candidates if c[0] not in used]
                if fresh:
                    candidates = fresh
                used_families = {_staple_family(f["name"]) for f in selected
                                 if f.get("category") == "staple"}
                distinct = [c for c in candidates if _staple_family(c[0]) not in used_families]
                candidates = distinct
            if not candidates and category == "dairy":
                category = "booster"
                candidates = [c for c in NUTRITIONIST_CATALOG if c[2] == "booster"
                              and (c[0] not in used or c[2] == "staple")
                              and all(c[0] != f.get("name") for f in selected)
                              and _fits_diet_food(c, diet)
                              and (tag in c[1]) and allergy_ok(c)]
            if not candidates:
                continue
            # Diet-signature proteins are favored for lunch/dinner, but only when permitted.
            signature = _diet_signature(diet) if category == "protein" and tag in ("lunch", "dinner") else []
            signature_names = {x[0] for x in signature}
            if signature_names:
                preferred_candidates = [c for c in candidates if c[0] in signature_names]
                if preferred_candidates:
                    candidates = preferred_candidates

            remaining_slots = max(1, len(cats) - cat_index)
            target_kcal_for_item = max(45.0, (budget - meal_kcal) / remaining_slots)
            # Score each food using actual nutrients, macro relevance, a profile-specific
            # tie-break, and a modest variety bonus. Serving size is then scaled to budget.
            ranked = []
            for c in candidates:
                nutr = _item_nutrients(c, df)
                kcal = max(float(nutr.get("kcal", 0)), 1.0)
                protein = float(nutr.get("protein", 0))
                # Protein categories should favor protein density, other categories fit calories.
                calorie_error = abs(kcal - target_kcal_for_item) / max(target_kcal_for_item, 1.0)
                protein_bonus = (protein / max(kcal, 1)) if category == "protein" else 0.0
                protein_goal = protein_target * pct[i] if category == "protein" else 0.0
                protein_error = (abs(protein - protein_goal) / max(protein_goal, 1.0)
                                 if category == "protein" else 0.0)
                searchable = (str(c[0]) + " " + str(c[3])).lower()
                preference_bonus = 0.35 if any(term in searchable for term in preferred) else 0.0
                tie = int(hashlib.sha256(f"{profile_seed}:{i}:{category}:{c[0]}".encode()).hexdigest()[:6], 16) / 0xFFFFFF
                score = (calorie_error + protein_error * 0.55
                         - min(protein_bonus, 0.5) * 0.20 - preference_bonus + tie * 0.08)
                ranked.append((score, c, nutr))
            ranked.sort(key=lambda x: x[0])
            # Pick among a small set of strong candidates using the profile-specific tie-break.
            shortlist = ranked[:min(4, len(ranked))]
            pick_index = (profile_seed + i * 7 + cat_index * 3) % len(shortlist)
            _, item, base_nutr = shortlist[pick_index]
            base_portion = max(float(item[4]), 1.0)
            base_kcal = max(float(base_nutr.get("kcal", 0)), 1.0)
            # Protein servings respond to the user's weight-based target;
            # other portions respond to the meal's calorie allocation.
            if category == "protein":
                protein_goal = protein_target * pct[i]
                base_protein = max(float(base_nutr.get("protein", 0)), 1.0)
                max_scale = 1.75
                scale = min(max_scale, max(0.65, protein_goal / base_protein))
            else:
                max_scale = {"staple": 2.0, "dairy": 1.5, "vegetable": 1.2,
                             "fruit": 1.0, "booster": 1.0}.get(category, 1.5)
                scale = min(max_scale, max(0.65, target_kcal_for_item / base_kcal))
            # Respect practical as-eaten serving ranges when scaling for calorie
            # needs. In particular, a higher target must not become several whole
            # apples or an implausibly large bowl of nuts at one sitting.
            min_g, max_g = _portion_bounds(item)
            grams = max(min_g, min(max_g, base_portion * scale))
            factor = grams / base_portion
            nutr = {k: float(v) * factor for k, v in base_nutr.items()}
            selected.append({
                "name": item[0], "category": item[2], "portion_g": int(round(grams)),
                "substitute": item[5], "expansion": item[6],
                "kcal": round(nutr.get("kcal", 0)),
                "protein": round(nutr.get("protein", 0), 1),
                "carbs": round(nutr.get("carbs", 0), 1),
                "fat": round(nutr.get("fat", 0), 1),
                "fiber": round(nutr.get("fiber", 0), 1),
                "fe": round(nutr.get("fe", 0), 1), "ca": round(nutr.get("ca", 0)),
                "vitc": round(nutr.get("vitc", 0), 1),
                "p": round(nutr.get("p", 0), 1),
                "vitd": round(nutr.get("vitd", 0), 2), "vite": round(nutr.get("vite", 0), 2),
                "mg": round(nutr.get("mg", 0), 1), "mn": round(nutr.get("mn", 0), 3),
                "zn": round(nutr.get("zn", 0), 2), "k": round(nutr.get("k", 0), 1),
                "na": round(nutr.get("na", 0), 1), "se": round(nutr.get("se", 0), 2),
                "cu": round(nutr.get("cu", 0), 2),
            })
            used.add(item[0])
            meal_kcal += nutr.get("kcal", 0)

        meal_kcal = sum(float(f.get("kcal", 0)) for f in selected)
        recipe = _pick_recipe(recipe_rows, df, budget, diet, label, i,
                              used_recipes, allergy_terms, disliked, preferred)
        if recipe:
            used_recipes.add(recipe["recipe_name"])
        plates.append({"label": label, "plate": selected, "kcal": round(meal_kcal),
                       "recipe": recipe})

    _optimize_portions(plates, targets, pct)
    for meal in plates:
        meal["kcal"] = round(sum(float(f.get("kcal", 0) or 0) for f in meal.get("plate", [])))
        for food in meal.get("plate", []):
            for key in daily_micro:
                daily_micro[key] += float(food.get(key, 0) or 0)

    ref = _micro_reference(user, targets)
    micros = {k: round(daily_micro[k], 2) for k in
              ("fe", "ca", "vitc", "vitd", "vite", "mg", "mn", "zn",
               "k", "na", "p", "se", "cu", "fiber")}
    return {"meals": plates, "micros": micros, "micro_ref": ref, "diet": diet,
            "allergies": allergy_terms, "disliked_foods": disliked}


def substitute_food(nutritionist, df, meal_label, missing_food):
    """Find a real, nutrition-computed ALTERNATIVE for a food in a given meal so the
    user can follow the plan even when they don't have a specific item today.
    E.g. "I don't have paneer for dinner -> give me toor dal instead."

    `nutritionist` = the plan's nutritionist dict {meals:[{label, plate:[...]}], diet}.
    Selection keeps the same CATEGORY (so the plate stays balanced), picks an item
    tagged for that meal time, one the diet allows, that is NOT already used anywhere
    in the day, and whose kcal is closest to the food being replaced.

    Returns {ok:True, meal, original, replacement, kcal_delta} or {ok:False, error}.
    The replacement is served at ITS OWN realistic as-eaten portion (e.g. a bowl
    of ~190g cooked dal rather than a 190g slab of paneer).  For cooked-from-dry
    foods an honest volume_note is added (e.g. "~63g dry -> 190g cooked"), so the
    user understands why a gram of dal is not the same as a gram of paneer.
    """
    diet = (nutritionist or {}).get("diet") or "veg"
    meals = (nutritionist or {}).get("meals") or []
    missing = str(missing_food or "").strip().lower()
    wants_meal = str(meal_label or "").strip().lower()

    def find_in(meal):
        for f in meal.get("plate", []):
            nm = str(f.get("name", "")).lower()
            if missing and (missing in nm or nm in missing):
                return f
        return None

    # 1. locate the target meal (by label) then the food; fall back to scanning
    matched_meal = None
    for m in meals:                                   # label match (ci, contains)
        lbl = str(m.get("label", "")).lower()
        if wants_meal and (wants_meal in lbl or lbl in wants_meal):
            matched_meal = m
            break
    if matched_meal is None and len(meals) == 1:      # single-meal plan
        matched_meal = meals[0]
    food = find_in(matched_meal) if matched_meal else None
    if food is None and matched_meal is not None:     # typed food in the wrong meal
        for m in meals:
            food = find_in(m)
            if food is not None:
                matched_meal = m
                break
    if matched_meal is None:
        return {"ok": False,
                "error": f"Could not find a meal matching {meal_label!r}."}
    if food is None:
        have = ", ".join(f.get("name", "") for f in matched_meal.get("plate", []))
        return {"ok": False,
                "error": f"'{missing_food}' isn't in {matched_meal['label']}. "
                         f"This meal has: {have or 'nothing yet'}."}

    cat = food.get("category", "staple")
    kcal_target = float(food.get("kcal", 0) or 0)
    tag = _meal_tag(matched_meal.get("label", ""))
    used_today = {str(f.get("name", "")).strip().lower()
                  for m in meals for f in m.get("plate", [])}
    used_in_meal = {str(f.get("name", "")).strip().lower()
                    for f in matched_meal.get("plate", [])}

    # 2. Prefer a same-category, meal-appropriate and not-yet-used food. If a
    # slot has no such option (e.g. paneer at a vegetarian breakfast), allow a
    # protein from another slot or one already used in another meal. Never add
    # a duplicate to this meal, and keep the user's diet/category constraints.
    best = None
    for c in NUTRITIONIST_CATALOG:
        name = str(c[0]).strip()
        name_key = name.lower()
        if name_key == str(food.get("name", "")).strip().lower() or name_key in used_in_meal:
            continue
        if c[2] != cat:
            continue
        if not _fits_diet_food(c, diet):
            continue
        searchable = (str(c[0]) + " " + str(c[3])).lower()
        allergy_terms = list((nutritionist or {}).get("allergies") or [])
        dislikes = list((nutritionist or {}).get("disliked_foods") or [])
        if _allergy_blocked(c, allergy_terms) or any(
                str(term).strip().lower() in searchable for term in dislikes if str(term).strip()):
            continue
        nutr = _item_nutrients(c, df)
        if nutr["kcal"] <= 0:
            continue
        base_portion = max(float(c[4]), 1.0)
        desired_scale = (kcal_target / max(float(nutr["kcal"]), 1.0))
        if cat == "protein" and float(nutr.get("protein", 0)) > 0:
            original_protein = float(food.get("protein", 0) or 0)
            if original_protein > 0:
                desired_scale = original_protein / float(nutr["protein"])
        desired_scale = min(1.5, max(0.65, desired_scale))
        min_g, max_g = _portion_bounds(c)
        grams = max(min_g, min(max_g, base_portion * desired_scale))
        factor = grams / base_portion
        adjusted = {k: float(v) * factor for k, v in nutr.items()}
        meal_appropriate = c[2] == "booster" or tag in c[1]
        already_used_today = name_key in used_today
        # Match the replacement's served nutrition, not just its default
        # catalogue serving, so substitutions preserve a similar plate size.
        protein_delta = abs(float(adjusted.get("protein", 0)) - float(food.get("protein", 0) or 0))
        score = (not meal_appropriate, already_used_today,
                 abs(adjusted["kcal"] - kcal_target) + 2.0 * protein_delta)
        if best is None or score < best[0]:
            best = (score, c, adjusted, grams)
    if best is None:
        return {"ok": False,
                "error": f"No suitable {cat} alternative left for "
                         f"'{food['name']}' that fits this meal + your diet today."}

    _sc, c, nutr, grams = best
    repl = {"name": c[0], "category": c[2], "portion_g": int(round(grams)),
            "substitute": c[5], "expansion": c[6],
            "kcal": round(nutr["kcal"]),
            "protein": round(nutr["protein"], 1), "carbs": round(nutr["carbs"], 1),
            "fat": round(nutr["fat"], 1), "fiber": round(nutr["fiber"], 1),
            "fe": round(nutr["fe"], 1), "ca": round(nutr["ca"]),
            "vitc": round(nutr["vitc"], 1), "p": round(nutr.get("p", 0), 1),
            "vitd": round(nutr.get("vitd", 0), 2), "vite": round(nutr.get("vite", 0), 2),
            "mg": round(nutr.get("mg", 0), 1), "mn": round(nutr.get("mn", 0), 3),
            "zn": round(nutr.get("zn", 0), 2), "k": round(nutr.get("k", 0), 1),
            "na": round(nutr.get("na", 0), 1), "se": round(nutr.get("se", 0), 2),
            "cu": round(nutr.get("cu", 0), 2)}
    if tag not in c[1] and c[2] != "booster":
        repl["plan_note"] = "This food is usually included in a different meal slot."
    elif str(c[0]).strip().lower() in used_today:
        repl["plan_note"] = "This food is also included in another meal today."
    # Volume/density honesty note: when the replacement cooks up from less dry
    # weight (expansion > 1), tell the user how much dry food goes into the plate
    # vs the as-eaten weight.  E.g. "~63g dry toor dal → 190g cooked" so the
    # user understands why 100g paneer ≠ 100g dal.
    if c[6] > 1.0:
        dry_g = round(grams / c[6])
        repl["volume_note"] = (
            f"~{dry_g}g dry → {round(grams)}g cooked ({c[6]}× expansion)"
        )
    protein_delta = round(float(repl["protein"]) - float(food.get("protein", 0) or 0), 1)
    if abs(protein_delta) >= 3:
        existing_note = repl.get("plan_note", "")
        protein_note = f"Protein changes by {protein_delta:+.1f}g at this realistic serving."
        repl["plan_note"] = (existing_note + " " + protein_note).strip()
    return {"ok": True,
            "meal": matched_meal["label"],
            "original": {"name": food["name"], "category": cat,
                         "portion_g": food.get("portion_g"),
                         "kcal": food.get("kcal")},
            "replacement": repl,
            "kcal_delta": round(repl["kcal"] - kcal_target, 1),
            "protein_delta": protein_delta}


def _pick_recipe(rec_df, df, budget, diet, label, idx, used=None,
                 allergy_terms=(), disliked=(), preferred=()):
    """Return the best-matching prepared recipe for a meal slot, filtering by diet
    and preferring one whose estimated per-serving kcal is close to the slot budget.
    `used` is a set of already-returned recipe names, evicted to guarantee variety."""
    if rec_df is None or len(rec_df) == 0:
        return None
    # diet filter by scanning ingredient text, applying the SAME diet model as
    # _filter_diet / _fits_diet_food (meat/fish/egg/dairy availability per diet).
    d = normalize_diet(diet)
    meat_off = d in ("veg", "vegan", "eggetarian", "fishetarian")
    fish_off = d in ("veg", "vegan", "eggetarian")
    egg_off = d in ("veg", "vegan")
    dairy_off = (d == "vegan")
    filtered = []
    for _, r in rec_df.iterrows():
        ing = str(r.get("Ingredients", "")).lower()
        nm = str(r.get("RecipeName", ""))
        if used and nm in used:
            continue
        searchable = (nm + " " + ing).lower()
        if _allergy_text_blocked(searchable, allergy_terms):
            continue
        if any(str(term).strip().lower() in searchable
               for term in disliked if str(term).strip()):
            continue
        if meat_off and any(w in ing for w in _TRUE_MEAT):
            continue
        if fish_off and any(w in ing for w in _TRUE_FISH):
            continue
        if egg_off and any(w in ing for w in _TRUE_EGG):
            continue
        if dairy_off and any(w in ing for w in _TRUE_DAIRY):
            continue
        filtered.append((nm, str(r.get("Ingredients", "")), r.get("Servings")))
    if not filtered:
        return None
    # sample a spread of recipes (cheap) and pick the closest kcal match with good coverage
    step = max(1, len(filtered) // 80)
    best_nm, best_est, bestscore, best_cover = None, None, 1e18, 0.0
    for k in range(0, len(filtered), step):
        nm, ing, sv = filtered[k]
        est = estimate_recipe_nutrition(ing, sv, df)
        if est["coverage"] < 0.4:
            continue
        score = abs(est["per_serve"]["kcal"] - budget)
        if any(str(term).strip().lower() in (nm + " " + ing).lower()
               for term in preferred if str(term).strip()):
            score *= 0.65
        if score < bestscore:
            bestscore, best_nm, best_est, best_cover = score, nm, est, est["coverage"]
    if best_nm is None:
        return None
    return {"recipe_name": best_nm, "role": "optional_recipe",
            "per_serve": {k: round(v, 1) for k, v in best_est["per_serve"].items()},
            "coverage": round(best_cover, 2),
            "matched_foods": best_est["matched_foods"][:6]}


def _match_nutrient_row(df, food_name):
    """Match a user-supplied food name to an IFCT row by startswith/substring
    (case-insensitive). Returns the nutrient row dict or None."""
    nm = df["name"].astype(str).str.strip()
    s = str(food_name or "").strip().lower()
    if not s:
        return None
    for mode in ("startswith", "contains"):
        m = nm.str.lower().str.startswith(s) if mode == "startswith" else nm.str.lower().str.contains(s, na=False)
        hit = nm[m]
        if len(hit) > 0:
            return _cat_row(df, hit.iloc[0])
    return None


def sum_intake(foods, df):
    """Sum the macro+micro of logged foods: foods=[{name, grams}]. Matches each
    name to an IFCT food, scales its per-100g nutrients by grams. Returns totals
    plus a per-item breakdown and any unmatched items (honest)."""
    totals = {"kcal": 0.0, "protein": 0.0, "carbs": 0.0, "fat": 0.0,
              "fiber": 0.0, "fe": 0.0, "ca": 0.0, "vitc": 0.0, "p": 0.0}
    items, unmatched = [], []
    for f in foods or []:
        grams = float(f.get("grams") or f.get("g") or 0)
        if grams <= 0:
            continue
        row = _match_nutrient_row(df, f.get("name"))
        if row is None:
            unmatched.append({"name": f.get("name"), "grams": grams})
            continue
        nutr = _nutr_from_row(row, grams)
        for k in totals:
            totals[k] += nutr[k]
        items.append({"name": f.get("name"), "matched": True,
                      "grams": grams, **{k: round(v, 2) for k, v in nutr.items()}})
    return {"totals": totals, "items": items, "unmatched": unmatched}


def adapt_targets(base, actual):
    """Adapt tomorrow's targets toward yesterday's actual intake. Gently closes
    25% of the gap so the plan converges on what the user really eats without
    swinging wildly: over-ate kcal -> lower tomorrow; under-ate protein -> raise."""
    adj = {}
    for k, t in (base or {}).items():
        if k in ("kcal", "protein", "carbs", "fat", "fiber"):
            gap = t - float(actual.get(k, 0))
            adj[k] = round(max(t + 0.25 * gap, 0), 1)
    return adj


def generate_personalized_plan(df, exercises, user, model):
    # deterministic calorie + macro targets
    bmr = bmr_mifflin(user['age'], user['gender'], user['height'], user['weight'])
    tdee = tdee_from_bmr(bmr, user['activity'])
    targets = nutrition_targets(user, tdee)
    plan_notes = []
    goal_text = str(user.get("goal", "")).lower()
    if any(word in goal_text for word in ("muscle", "strength", "lean muscle")) \
            and int(user.get("workout_days", 0) or 0) < 2:
        plan_notes.append(
            "Your goal mentions muscle or strength, but you selected fewer than two workout days. "
            "The calorie target stays near maintenance until you add regular strength training.")
    if user.get("body_type") not in (None, "", "unspecified"):
        plan_notes.append(
            "Body-type labels are self-described and do not set calorie or macro targets; "
            "your measurements, activity, goal, and food preferences do.")

    # get user's 'diet' normalized to one canonical value (veg/vegan/eggetarian/
    # fishetarian/nonveg) — see normalize_diet.
    udiet = normalize_diet(user['diet'])

    # Build the single source-of-truth meal plan (same plates feed the API,
    # console, and target-vs-recommended totals).
    try:
        nutri = build_nutritionist(df, user, targets, int(user.get('meals', 5)),
                                   udiet)
    except Exception as exc:
        nutri = {"meals": [], "micros": {}, "micro_ref": {}, "diet": udiet}
        plan_notes.append(f"Meal generation could not complete: {type(exc).__name__}.")
    meals_code = [meal.get("plate", []) for meal in nutri.get("meals", [])]
    recommended = {key: sum(float(food.get(key, 0) or 0)
                            for meal in nutri.get("meals", [])
                            for food in meal.get("plate", []))
                   for key in ("kcal", "protein", "carbs", "fat", "fiber")}
    daily = {key: round(value, 1) for key, value in recommended.items()}
    # workout
    workout = phase_12_workout_plan(exercises, user, user.get('workout_days', 5))

    kcal_target = float(targets.get("kcal", 0) or 0)
    kcal_actual = recommended["kcal"]
    protein_target = float(targets.get("protein", 0) or 0)
    protein_actual = recommended["protein"]
    if kcal_target and kcal_actual < kcal_target * 0.90:
        plan_notes.append(
            f"The current meal choices estimate {kcal_actual:.0f} kcal against your "
            f"{kcal_target:.0f} kcal target. Add another meal or choose a larger practical serving.")
    if protein_target and protein_actual < protein_target * 0.85:
        plan_notes.append(
            f"The current foods estimate {protein_actual:.0f}g protein against your "
            f"{protein_target:.0f}g target. Choose another suitable protein food or serving.")
    nutri["notes"] = plan_notes

    return {
        "user": user, "bmi": user['weight'] / (user['height'] / 100) ** 2,
        "bmr": bmr, "tdee": tdee, "targets": targets,
        "meals": meals_code, "daily": daily, "workout": workout,
        "nutritionist": nutri,
        "plan_notes": plan_notes,
    }

def phase_17_run_demo(df, exercises, best_name, model, user=None,
                      scaler=None, feature_cols=None):
    print("\n" + "=" * 72)
    print("PHASE 17: GENERATE THE PLAN AND SAVE THE MODEL")
    print("=" * 72)
    print(f"Classifier selected by validation macro-F1: {best_name} ({type(model).__name__})")
    user = user if user is not None else get_user_profile()
    plan = generate_personalized_plan(df, exercises, user, model)
    us = plan['user']
    bmi = plan['bmi']; t = plan['targets']
    print(f"\nUser: age={us['age']}, gender={us['gender']}, height={us['height']} cm, "
          f"weight={us['weight']} kg, activity={us['activity']}, goal={us['goal']}, diet={us['diet']}")
    print(f"BMI = {bmi:.1f} | BMR = {plan['bmr']:.0f} kcal | TDEE = {plan['tdee']:.0f} kcal")
    print(f"Targets: kcal={t['kcal']:.0f}, protein={t['protein']:.1f}g, "
          f"carbs={t['carbs']:.0f}g, fat={t['fat']:.1f}g, fiber={t['fiber']:.1f}g")
    for note in plan.get("plan_notes", []):
        print("Plan note:", note)
    # Target vs Recommended comparison for the detailed meal plates below.
    dt = plan['daily']
    print("\n  TARGET vs RECOMMENDED (daily totals):")
    print(f"    {'Nutrient':<12}{'Target':>10}{'Recommended':>14}{'Diff':>10}")
    for k, label in [('kcal','kcal'), ('protein','protein(g)'),
                     ('carbs','carbs(g)'), ('fat','fat(g)'), ('fiber','fiber(g)')]:
        t = plan['targets'][k]; r = dt[k]
        print(f"    {label:<12}{t:>10.1f}{r:>14.1f}{r-t:>+10.1f}")
    # Print the nutritionist meal plan.
    nutri = plan.get("nutritionist") or {}
    nmeals = nutri.get("meals") or []
    if nmeals:
        print("\nINDIAN MEAL PLAN (profile-filtered foods + optional recipe ideas)")
        for m in nmeals:
            print(f"\n  [{m['label']}]  ~{m['kcal']} kcal")
            for f in m["plate"]:
                print(f"    - {f['name']} ({f['portion_g']}g): {f['kcal']} kcal | "
                      f"P {f['protein']}g C {f['carbs']}g F {f['fat']}g Fbr {f['fiber']}g | "
                      f"Fe {f['fe']}mg Ca {f['ca']}mg VitC {f['vitc']}mg")
            r = m.get("recipe")
            if r:
                kk = r["per_serve"]["kcal"]
                print(f"    Recipe: {r['recipe_name']} (est {kk:.0f} kcal/serve, "
                      f"coverage {r['coverage']:.0%})")
        micros, ref = nutri.get("micros") or {}, nutri.get("micro_ref") or {}
        if micros:
            print("\n  DAILY MICRONUTRIENTS (recommended vs. plate):")
            for k, lab in [("fe", "Iron(mg)"), ("ca", "Calcium(mg)"),
                           ("vitc", "VitaminC(mg)"), ("vitd", "VitaminD(µg)"),
                           ("vite", "VitaminE(mg)"), ("mg", "Magnesium(mg)"),
                           ("mn", "Manganese(mg)"), ("zn", "Zinc(mg)"),
                           ("k", "Potassium(mg)"), ("na", "Sodium(mg)"),
                           ("p", "Phosphorus(mg)"), ("se", "Selenium(µg)"),
                           ("cu", "Copper(mg)"), ("fiber", "Fiber(g)")]:
                got = micros.get(k, 0); tgt = ref.get(k)
                bar = "OK" if tgt and got >= tgt else ("low" if tgt else "")
                precision = 3 if got < 0.1 else (2 if got < 10 else 1)
                print(f"    {lab:<13} {got:8.{precision}f}   target ~{tgt}   {bar}")
    print(f"\nWorkout plan ({len(plan['workout'])} training days):")
    for d in plan['workout']:
        ex = ", ".join(e.get("name") for e in d["exercises"])
        print(f"  Day {d['day']} ({d['body_part']}; {d['sets_reps']}): {ex}")
    if not plan['workout']:
        print("  No resistance-training days selected.")

    # ---- save model bundle (the ACTUAL fitted model object + provenance) ----
    bundle = {
        "model": model, "algorithm": best_name,
        "model_type": type(model).__name__,
        "scaler_mean": scaler.mean_.copy() if scaler is not None else None,
        "scaler_std": scaler.std_.copy() if scaler is not None else None,
        "note": "From-scratch food-group classifier; nutrition plans use transparent rules and food data.",
        "features": list(feature_cols or ["enerc_kcal","protcnt","choavldf","fatce","fibtg",
                     "water","ash","starch","vitc","vitd","vite",
                     "ca","fe","mg","mn","zn","k","na","p","se","cu"]),
    }
    mp = os.path.join(MODEL_DIR, "food_group_model.pkl")
    with open(mp, "wb") as fh:
        pickle.dump(bundle, fh)
    print("\nSaved model:", mp)
    return plan

# ==============================================================================
# PHASE 18: RUN THE FULL PIPELINE
# ==============================================================================
def main():
    print("=" * 72)
    print("NUTRITION AND FITNESS PLANNER — ML PIPELINE")
    print("=" * 72)

    food, exercises = load_datasets()
    macro_cols = phase_02_dataset_eda(food, exercises)
    phase_03_data_quality(food, macro_cols)
    df = phase_04_preprocess_features(food, macro_cols)
    feature_cols = phase_05_select_features(df)

    # Classifier lifecycle: fit -> validation tuning -> final held-out test.
    # The calorie regressor and diet-tag classifier use their own splits in
    # phase 7 because they solve different prediction tasks.
    (x_train, x_test, y_train, y_test, x_train_scaled, x_test_scaled, sc, results,
     lr_reg, ols, df, feature_cols, X, y, models) = phase_07_train_models(df, feature_cols)

    tuned_params = phase_08_tune_models(x_train, y_train)

    # Evaluate the trained models.
    models_reg = models
    best, km6 = phase_09_evaluate_models(
        models_reg, results, x_train_scaled, y_train, x_test_scaled, y_test,
        df, feature_cols, X, y, tuned_params)

    print("\n" + "=" * 72)
    print("POPULATING FOOD RECOMMENDER + WORKOUT (deterministic, documented)")
    print("=" * 72)

    # Ask whether to use your own details or the built-in sample user. Falls
    # back to the sample user automatically if run non-interactively (CI/scripts).
    try:
        _use_own = input("\nEnter your own details for a personalised plan? [y/N]: ").strip().lower()
    except EOFError:
        _use_own = ""
    if _use_own == "y":
        try:
            plan_user = input_profile()
        except Exception as exc:
            # Never let a bad/empty interactive entry stop the demo: fall back to
            # the sample user so a diet + workout plan ALWAYS prints.
            print(f"\n[input_profile error: {exc}] Falling back to the sample user.")
            plan_user = get_user_profile()
    else:
        plan_user = get_user_profile()

    try:
        plan = phase_17_run_demo(df, exercises, best, models[best], plan_user,
                                 scaler=sc, feature_cols=feature_cols)
    except Exception as exc:
        print(f"\n[plan generation error: {exc}] Retrying with the sample user.")
        plan = phase_17_run_demo(df, exercises, best, models[best], get_user_profile(),
                                 scaler=sc, feature_cols=feature_cols)
    print("\n" + "=" * 72)
    print("PIPELINE COMPLETE.")
    print("=" * 72)

if __name__ == "__main__":
    main()
