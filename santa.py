import numpy as np
import pandas as pd


train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

y = train["is_nice"].astype(int).to_numpy(dtype=np.float64)


def canonical_gender_series(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).str.strip().str.lower()
    s = s.replace({"m": "male", "f": "female"})
    s = s.mask(s.eq(""), "unknown")
    return s

def canonical_region_series(s: pd.Series) -> pd.Series:
    s = s.fillna("").astype(str).str.strip().str.lower()
    s = s.mask(s.eq(""), "unknown")
    return s

def target_encode_series(train_cat: pd.Series, y_arr: np.ndarray, test_cat: pd.Series, smoothing: float):
    gm = float(y_arr.mean())
    stats = (pd.DataFrame({"cat": train_cat.values, "y": y_arr})
             .groupby("cat")["y"]
             .agg(["mean", "count"]))
    enc = (stats["mean"] * stats["count"] + smoothing * gm) / (stats["count"] + smoothing)
    tr = train_cat.map(enc).fillna(gm).to_numpy(dtype=np.float64)
    te = test_cat.map(enc).fillna(gm).to_numpy(dtype=np.float64)
    return tr, te, gm

def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -50, 50)
    return 1.0 / (1.0 + np.exp(-z))

def f1_for_threshold(y_true: np.ndarray, probs: np.ndarray, thr: float) -> float:
    pred = (probs >= thr).astype(np.int32)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

def best_threshold(y_true: np.ndarray, probs: np.ndarray, lo: int = 15, hi: int = 86):
    best_thr, best_f1 = 0.5, -1.0
    for i in range(lo, hi + 1):
        thr = i / 100.0
        f1 = f1_for_threshold(y_true, probs, thr)
        if f1 > best_f1:
            best_f1, best_thr = f1, thr
    return best_thr, best_f1


train["gender"] = canonical_gender_series(train.get("gender"))
test["gender"]  = canonical_gender_series(test.get("gender"))

train["region"] = canonical_region_series(train.get("region"))
test["region"]  = canonical_region_series(test.get("region"))


train_dt = pd.to_datetime(train.get("letter_date"), errors="coerce")
test_dt  = pd.to_datetime(test.get("letter_date"), errors="coerce")

train["month"] = train_dt.dt.month
train["day"]   = train_dt.dt.day
test["month"]  = test_dt.dt.month
test["day"]    = test_dt.dt.day

month_def = int(round(train["month"].mean())) if train["month"].notna().any() else 12
day_def   = int(round(train["day"].mean())) if train["day"].notna().any() else 15

train["month"] = train["month"].fillna(month_def)
train["day"]   = train["day"].fillna(day_def)
test["month"]  = test["month"].fillna(month_def)
test["day"]    = test["day"].fillna(day_def)


num_cols = ["age", "avg_grade", "chores_hours_per_week", "screen_hours_per_day"]
for c in num_cols:
    train[c] = pd.to_numeric(train[c], errors="coerce")
    test[c]  = pd.to_numeric(test[c], errors="coerce")
    m = float(train[c].mean())
    train[c] = train[c].fillna(m)
    test[c]  = test[c].fillna(m)


g_tr, g_te, global_mean = target_encode_series(train["gender"], y, test["gender"], smoothing=1.0)
r_tr, r_te, _           = target_encode_series(train["region"], y, test["region"], smoothing=2.0)


tr_age    = train["age"].to_numpy(np.float64)
tr_grade  = train["avg_grade"].to_numpy(np.float64)
tr_chores = train["chores_hours_per_week"].to_numpy(np.float64)
tr_screen = train["screen_hours_per_day"].to_numpy(np.float64)
tr_month  = train["month"].to_numpy(np.float64)
tr_day    = train["day"].to_numpy(np.float64)

te_age    = test["age"].to_numpy(np.float64)
te_grade  = test["avg_grade"].to_numpy(np.float64)
te_chores = test["chores_hours_per_week"].to_numpy(np.float64)
te_screen = test["screen_hours_per_day"].to_numpy(np.float64)
te_month  = test["month"].to_numpy(np.float64)
te_day    = test["day"].to_numpy(np.float64)

tr_inter = (tr_grade * tr_chores) / 10.0
te_inter = (te_grade * te_chores) / 10.0
tr_diff  = tr_chores - tr_screen
te_diff  = te_chores - te_screen

X_train = np.column_stack([
    tr_age, tr_grade, tr_chores, tr_screen,
    tr_month, tr_day,
    g_tr, r_tr,
    tr_inter, tr_diff
]).astype(np.float64)

X_test = np.column_stack([
    te_age, te_grade, te_chores, te_screen,
    te_month, te_day,
    g_te, r_te,
    te_inter, te_diff
]).astype(np.float64)

mu = X_train.mean(axis=0)
sigma = X_train.std(axis=0)
sigma = np.where(sigma == 0, 1.0, sigma)

X_train = (X_train - mu) / sigma
X_test  = (X_test - mu) / sigma

n, d = X_train.shape
w = np.zeros(d, dtype=np.float64)
b = 0.0

lr = 0.25
epochs = 6000
l2 = 2e-3
patience = 120
best_loss = float("inf")
best_w = w.copy()
best_b = b
wait = 0
eps = 1e-12

for _ in range(epochs):
    z = X_train @ w + b
    p = sigmoid(z)

    loss = -np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)) + 0.5 * l2 * np.sum(w * w)

    if loss + 1e-8 < best_loss:
        best_loss = loss
        best_w = w.copy()
        best_b = b
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            break

    diff = (p - y)
    grad_w = (X_train.T @ diff) / n + l2 * w
    grad_b = float(diff.mean())

    w -= lr * grad_w
    b -= lr * grad_b

    lr *= 0.9995

w, b = best_w, best_b


train_probs = sigmoid(X_train @ w + b)
thr, f1 = best_threshold(y.astype(np.int32), train_probs, lo=15, hi=86)


test_probs = sigmoid(X_test @ w + b)
preds = (test_probs >= thr).astype(np.int32)

submission = pd.DataFrame({"child_id": test["child_id"].values, "is_nice": preds})
submission = submission.sort_values("child_id")
submission.to_csv("submission.csv", index=False)
