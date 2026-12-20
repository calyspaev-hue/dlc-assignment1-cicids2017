# %% [markdown]
# # DLC Assignment 1 — Leakage-free data engineering and MLP-based intrusion detection on CIC-IDS2017
#
# Binary task: BENIGN (0) vs. any attack (1). The notebook runs end-to-end:
# Part A (EDA, leakage audit, group-aware split), Part B (LR + HistGradientBoosting),
# Part C (PyTorch residual MLP), Part D (multi-seed table, regime-shift check, error analysis).
# All numbers quoted in the report are written to `outputs/results.json` by this notebook.

# %%
# ---- Imports and global configuration ----
import os, json, time, glob, itertools, platform
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # render to files; the notebook also shows them inline via display()
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             precision_score, recall_score, f1_score, confusion_matrix)
from IPython.display import display, Image

DATA_DIR = os.path.join("data", "raw", "TrafficLabelling ")  # the official zip has a trailing space in the folder name
OUT = "outputs"; FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)
FAST = os.environ.get("FAST") == "1"     # debug mode: 5% row sample, fewer epochs (never used for reported numbers)
SEEDS = [42, 1024, 2026]                  # seeds required by the assignment
FPR_BUDGET = 0.01                         # operating point: max recall subject to validation FPR <= 1%
HOLDOUT_FILE = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"  # unseen attack scenario for the shift test
BLOCK_MIN = 1                             # length (minutes) of one capture block = the split group unit
N_THREADS = os.cpu_count()
torch.set_num_threads(N_THREADS)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
R = {}                                    # every reported number goes in here -> results.json

def savefig(name):
    """Save the current matplotlib figure at print resolution and show it inline."""
    path = os.path.join(FIG, name)
    plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close()
    display(Image(path, width=700))

R["hardware"] = {"cpu": platform.processor(), "threads": N_THREADS, "ram_gb": 31.4,
                 "python": platform.python_version(), "torch": torch.__version__,
                 "device": "CPU only (PyTorch CPU build; all models timed on the same CPU)"}
print(R["hardware"], "FAST =", FAST)

# %% [markdown]
# ## Part A.1 — Loading and raw audit
# The `GeneratedLabelledFlows` version of CIC-IDS2017 is used because it still contains Flow ID, IPs, ports and
# Timestamp. Those columns are needed to audit leakage and to build time-block groups, and are dropped from the model input afterwards.

# %%
# ---- Load all 8 daily CSV files (latin-1: web-attack labels contain the byte 0x96) ----
frames = []
for f in sorted(glob.glob(os.path.join(DATA_DIR, "*.csv"))):
    d = pd.read_csv(f, encoding="latin-1", low_memory=False)
    d.columns = d.columns.str.strip()          # raw headers have leading spaces
    d["source_file"] = os.path.basename(f)
    frames.append(d)
raw = pd.concat(frames, ignore_index=True); del frames
if FAST:
    raw = raw.sample(frac=0.05, random_state=0).sort_index()
print("raw shape:", raw.shape)

# Thursday-morning file is padded with fully empty rows -> count and drop them
feat_and_label = [c for c in raw.columns if c != "source_file"]
empty_rows = int(raw[feat_and_label].isna().all(axis=1).sum())
raw = raw[~raw[feat_and_label].isna().all(axis=1)].reset_index(drop=True)
raw["Label"] = raw["Label"].str.replace("\x96", "-", regex=False).str.strip()  # 'Web Attack \x96 XSS' -> 'Web Attack - XSS'
R["raw"] = {"rows_with_empty": int(raw.shape[0] + empty_rows), "empty_rows_dropped": empty_rows,
            "shape_after_empty_drop": list(raw.shape)}
print(R["raw"])

# %%
# ---- Class counts (BENIGN and every attack type) ----
# count flows per label on the raw data (before de-duplication) and plot them on a log axis
class_counts = raw["Label"].value_counts()
R["class_counts_raw"] = class_counts.to_dict()
display(class_counts.to_frame("flows"))
plt.figure(figsize=(8, 4.5))
ax = sns.barplot(x=class_counts.values, y=class_counts.index, color="#3b6ea5")
ax.set_xscale("log"); ax.set_xlabel("Number of flows (log scale)"); ax.set_ylabel("")
# print the exact count next to each bar so rare classes stay readable
for i, v in enumerate(class_counts.values):
    ax.text(v * 1.1, i, f"{v:,}", va="center", fontsize=8)
ax.set_title("CIC-IDS2017 class distribution (all 5 capture days)")
savefig("fig01_class_distribution.png")

# %%
# ---- NaN / ±Inf / negative values per numeric column ----
# identifier / ordering columns: audited separately, never used as model input
ID_COLS = ["Flow ID", "Source IP", "Source Port", "Destination IP", "Destination Port", "Timestamp"]
num_cols = [c for c in raw.columns if c not in ID_COLS + ["Label", "source_file"]]
# coerce every flow feature to float64 so NaN and ±Inf can be counted exactly
X_raw = raw[num_cols].apply(pd.to_numeric, errors="coerce").astype("float64")
nan_c = X_raw.isna().sum(); pinf_c = np.isposinf(X_raw).sum(); ninf_c = np.isneginf(X_raw).sum(); neg_c = (X_raw < 0).sum()
quality = pd.DataFrame({"NaN": nan_c, "+Inf": pinf_c, "-Inf": ninf_c, "negative": neg_c})
# keep only columns that actually contain a problem value
quality = quality[(quality > 0).any(axis=1)]
R["nan_inf"] = {"total_nan": int(nan_c.sum()), "total_pos_inf": int(pinf_c.sum()), "total_neg_inf": int(ninf_c.sum()),
                "per_column": quality.astype(int).to_dict(orient="index")}
display(quality)

# %%
# ---- Constant, near-constant and duplicated (identical) columns ----
# constant = one distinct value; near-constant = the most frequent value covers >= 99.9% of rows
nunique = X_raw.nunique(dropna=False)
constant = nunique[nunique <= 1].index.tolist()
top_freq = X_raw.apply(lambda s: s.value_counts(dropna=False, normalize=True).iloc[0])
near_constant = [c for c in top_freq[top_freq >= 0.999].index if c not in constant]
# identical columns: hash every column, then confirm equality inside hash collisions
hashes = {c: pd.util.hash_pandas_object(X_raw[c], index=False).sum() for c in num_cols if c not in constant}
dup_cols = []
for h, grp in pd.Series(hashes).groupby(lambda c: hashes[c]):
    cols = list(grp.index)
    for a, b in itertools.combinations(cols, 2):
        if X_raw[a].equals(X_raw[b]) and b not in dup_cols:
            dup_cols.append(b)   # keep the first, drop the later copy
R["columns"] = {"constant": constant, "near_constant_ge_99.9pct": near_constant, "identical_duplicates": dup_cols}
print(json.dumps(R["columns"], indent=1))

# %%
# ---- Duplicate records (exact rows, and feature vectors that occur with more than one label) ----
feat_keep = [c for c in num_cols if c not in constant + dup_cols]
Xk = X_raw[feat_keep].replace([np.inf, -np.inf], np.nan)
row_hash = pd.util.hash_pandas_object(Xk, index=False)           # one 64-bit hash per feature vector
lab_hash = pd.util.hash_pandas_object(pd.DataFrame({"h": row_hash, "y": raw["Label"]}), index=False)
dup_exact = int(lab_hash.duplicated().sum())                      # same features AND same label
labels_per_vec = pd.DataFrame({"h": row_hash, "y": raw["Label"]}).groupby("h")["y"].nunique()
conflict_vec = set(labels_per_vec[labels_per_vec > 1].index)
conflict_rows = int(row_hash.isin(conflict_vec).sum())
R["duplicates"] = {"exact_duplicate_rows_features_plus_label": dup_exact,
                   "full_row_duplicates_including_ids": int(raw.duplicated().sum()),
                   "rows_with_conflicting_labels": conflict_rows,
                   "conflicting_feature_vectors": len(conflict_vec)}
print(R["duplicates"])

# Drop: (1) rows whose identical feature vector carries different labels (ambiguous ground truth),
#       (2) later copies of exact duplicates (keep the chronologically first occurrence).
# Doing this BEFORE splitting guarantees the same vector can never sit in train and test at once.
keep = ~row_hash.isin(conflict_vec) & ~lab_hash.duplicated()
df = raw.loc[keep].reset_index(drop=True)
X_df = Xk.loc[keep].reset_index(drop=True).astype("float32")
del X_raw, Xk
R["after_dedup"] = {"rows": int(len(df)), "class_counts": df["Label"].value_counts().to_dict()}
print("rows after de-duplication:", len(df))

# %% [markdown]
# ## Part A.1b — Feature documentation and leakage-prone identifiers
# Identifiers (Flow ID, IPs, ports, Timestamp) are dropped from the model input: the attacker hosts and victim
# services are fixed in this testbed, so these fields would let a model memorise *who* talks rather than *how* the flow behaves.

# %%
# ---- Document every dropped / retained column ----
# one row per original column: decision (dropped / retained) and the reason, saved as feature_decisions.csv
doc = []
for c in ID_COLS:
    doc.append((c, "dropped", "identifier / ordering field (host, service or time memorisation)"))
for c in constant:
    doc.append((c, "dropped", "constant (zero variance) on the full dataset"))
for c in dup_cols:
    doc.append((c, "dropped", "exact copy of another column"))
for c in feat_keep:
    doc.append((c, "retained", "near-constant (>=99.9% one value), kept: may flag rare attacks" if c in near_constant else "flow statistic"))
feature_doc = pd.DataFrame(doc, columns=["column", "decision", "reason"])
feature_doc.to_csv(os.path.join(OUT, "feature_decisions.csv"), index=False)
R["n_features_model"] = len(feat_keep)
print(feature_doc["decision"].value_counts().to_dict(), "-> model features:", len(feat_keep))

# %% [markdown]
# ## Part A.2 — Group-aware 70/15/15 split and held-out regime-shift slice
# * The Friday-afternoon DDoS capture is removed entirely and kept as an **unseen-attack shift slice**.
# * Remaining flows are grouped into 1-minute **capture blocks** (day × block of flow start time).
#   Whole blocks go to one split, so no contiguous burst/session is cut by random row shuffling.
# * Blocks are assigned with `StratifiedGroupKFold` (20 folds → 14 train / 3 val / 3 test) to keep rare attacks present where possible.

# %%
# ---- Parse timestamps (two formats; afternoon hours are written 1-5 without AM/PM) ----
ts = pd.to_datetime(df["Timestamp"], format="mixed", dayfirst=True)
ts = ts + pd.to_timedelta(np.where(ts.dt.hour < 8, 12, 0), unit="h")   # captures run 08:40-17:10
df["start"] = ts
df["day"] = ts.dt.strftime("%a %d.%m")
df["block"] = df["day"] + " " + ts.dt.floor(f"{BLOCK_MIN}min").dt.strftime("%H:%M")
# binary target: 1 for any attack type, 0 for BENIGN (attack type is kept in 'Label' for error analysis)
df["y"] = (df["Label"] != "BENIGN").astype(np.int8)

# the whole Friday-afternoon DDoS capture becomes the regime-shift slice; everything else is the split pool
hold = df["source_file"] == HOLDOUT_FILE
pool_idx = np.where(~hold)[0]; shift_idx = np.where(hold)[0]
# safety: the held-out file must not share any time block with the pool
assert not set(df.loc[hold, "block"]) & set(df.loc[~hold, "block"]), "held-out slice overlaps pool blocks"

# 20 folds over capture blocks: rows of one block always share a fold; folds are stratified by attack type.
# Folds 0-13 -> train (70%), 14-16 -> validation (15%), 17-19 -> test (15%).
# sklearn warns that Heartbleed (11 flows) has fewer members than folds; such a class cannot reach every split.
sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)
fold = np.empty(len(pool_idx), dtype=int)
for k, (_, te) in enumerate(sgkf.split(pool_idx, df.loc[pool_idx, "Label"], groups=df.loc[pool_idx, "block"])):
    fold[te] = k
split = np.where(fold < 14, "train", np.where(fold < 17, "val", "test"))
df["split"] = "shift"
df.loc[pool_idx, "split"] = split
idx = {s: np.where(df["split"] == s)[0] for s in ["train", "val", "test", "shift"]}
R["split_sizes"] = {s: int(len(v)) for s, v in idx.items()}
R["split_pct_of_pool"] = {s: round(100 * len(idx[s]) / len(pool_idx), 2) for s in ["train", "val", "test"]}
print(R["split_sizes"], R["split_pct_of_pool"])

# %%
# ---- Proof of zero overlap between splits ----
# set of distinct values of a key column inside one split
def keys(s, col):
    return set(df.loc[idx[s], col])
overlap = {}
for a, b in itertools.combinations(["train", "val", "test", "shift"], 2):
    overlap[f"{a}-{b}"] = {
        "capture_blocks": len(keys(a, "block") & keys(b, "block")),
        "feature_vectors": len(set(row_hash[keep].values[idx[a]]) & set(row_hash[keep].values[idx[b]])),
        "flow_ids": len(keys(a, "Flow ID") & keys(b, "Flow ID")),
    }
R["overlap"] = overlap
display(pd.DataFrame(overlap).T)
assert all(v["capture_blocks"] == 0 and v["feature_vectors"] == 0 for v in overlap.values())
# Flow ID (5-tuple) can legitimately recur in different blocks (port reuse, long sessions);
# it is an identifier, is dropped from the input, and is reported for transparency.

# %%
# ---- Class distribution shift between splits ----
# flows per class and split, to show how the class mix shifts between train / val / test / shift
dist = pd.crosstab(df["Label"], df["split"])[["train", "val", "test", "shift"]]
dist_pct = (100 * dist / dist.sum()).round(3)
R["split_class_counts"] = dist.to_dict(orient="index")
display(dist)
plt.figure(figsize=(8, 5.5))
sns.heatmap(np.log10(dist + 1), annot=dist.values, fmt="d", cmap="Blues", cbar_kws={"label": "log10(flows+1)"},
            annot_kws={"fontsize": 7})
plt.title("Flows per class and split (numbers = counts)"); plt.ylabel(""); plt.xlabel("")
savefig("fig02_split_class_distribution.png")

# %% [markdown]
# ## Part A.3 — Train-only preprocessing
# `signed log1p` (stateless, compresses the heavy tails of byte/packet rates) → median `SimpleImputer` → `RobustScaler`.
# The imputer and scaler are fitted on **train rows only**; val/test/shift are only transformed.

# %%
def slog(a):
    """Stateless signed log transform: sign(x)*log1p(|x|). Uses no statistics, so it cannot leak."""
    return np.sign(a) * np.log1p(np.abs(a))

# stateless transform first, then imputer and scaler fitted on TRAIN rows only
X_all = slog(X_df.values.astype(np.float32))
imputer = SimpleImputer(strategy="median").fit(X_all[idx["train"]])
scaler = RobustScaler(quantile_range=(5, 95)).fit(imputer.transform(X_all[idx["train"]]))
def prep(rows):
    return scaler.transform(imputer.transform(X_all[rows])).astype(np.float32)
# the same fitted transform is applied to every split; y = binary target, lab = attack type
X = {s: prep(idx[s]) for s in idx}
y = {s: df["y"].values[idx[s]] for s in idx}
lab = {s: df["Label"].values[idx[s]] for s in idx}
# sanity: train columns are centred by the train median; nothing non-finite survives
assert np.isfinite(np.concatenate([X[s] for s in X])).all()
R["prep"] = {"imputer_fit_rows": int(len(idx["train"])), "pos_rate": {s: float(y[s].mean()) for s in y}}
print({s: X[s].shape for s in X}, R["prep"]["pos_rate"])

# %% [markdown]
# ## Part A.4 — Feature-level leakage audit
# Two scores per feature, both computed on train only:
# * **label AUC** – univariate ROC-AUC for attack vs. benign (|AUC−0.5|·2 → 0 = useless, 1 = perfect separator),
# * **burst dependence** – correlation ratio η² between the feature (ranked) and the 1-minute capture block, *among benign flows only*.
#   Benign traffic carries no attack semantics, so a high η² means the feature mostly encodes *which capture burst* a flow
#   came from (a session artefact). Under random grouping η² ≈ (k−1)/(n−1); this null value is reported for scale.
# Features that are both strong separators and burst-dependent, plus the TCP initial-window fields (a known OS/tool
# fingerprint of the attacker hosts in this testbed, Engelen et al. 2021), form an **ablation group** that is removed in a
# re-trained tree model to measure how much the detector relies on them.

# %%
# all audit statistics use the training split only
tr_y, tr_X = y["train"], X["train"]
ben = tr_y == 0
# capture block of every benign training flow, and the expected η² under random grouping
blk_tr = df["block"].values[idx["train"]][ben]
k_blocks = len(set(blk_tr)); eta2_null = (k_blocks - 1) / (ben.sum() - 1)
audit = []
for j, c in enumerate(feat_keep):
    # univariate separability of feature j (attack vs benign)
    auc = roc_auc_score(tr_y, tr_X[:, j])
    # η² of the ranked feature vs capture block among benign flows = between-block variance / total variance
    r = pd.Series(tr_X[ben, j]).rank().values
    grp = pd.Series(r).groupby(blk_tr)
    tot = ((r - r.mean()) ** 2).sum()
    eta2 = float((grp.count() * (grp.mean() - r.mean()) ** 2).sum() / tot) if tot > 0 else 0.0
    audit.append((c, abs(auc - 0.5) * 2, eta2))
audit = pd.DataFrame(audit, columns=["feature", "label_sep", "burst_eta2"]).sort_values("label_sep", ascending=False)
audit.to_csv(os.path.join(OUT, "leakage_audit.csv"), index=False)
# ablation group: the 5 strong separators (> 0.5) with the highest burst dependence + the TCP-window fingerprint fields
strong = audit[audit["label_sep"] > 0.5].sort_values("burst_eta2", ascending=False)
flagged = list(dict.fromkeys(strong["feature"].head(5).tolist() + ["Init_Win_bytes_forward", "Init_Win_bytes_backward"]))
R["leakage_audit"] = {"top10_by_separability": audit.head(10).round(4).to_dict(orient="records"),
                      "top10_by_burst_eta2": audit.sort_values("burst_eta2", ascending=False).head(10).round(4).to_dict(orient="records"),
                      "eta2_null": eta2_null, "n_blocks_benign_train": k_blocks, "ablation_group": flagged}
display(audit.sort_values("burst_eta2", ascending=False).head(12))
# scatter: x = burst dependence, y = separability; ablation group circled in red
plt.figure(figsize=(8, 5))
plt.scatter(audit["burst_eta2"], audit["label_sep"], s=18, color="#3b6ea5")
plt.scatter(audit.loc[audit["feature"].isin(flagged), "burst_eta2"], audit.loc[audit["feature"].isin(flagged), "label_sep"],
            s=40, facecolors="none", edgecolors="#c0392b", label="ablation group")
for n_, (_, r_) in enumerate(audit[audit["feature"].isin(flagged)].iterrows()):
    plt.annotate(r_["feature"], (r_["burst_eta2"], r_["label_sep"]), fontsize=7,
                 xytext=(5, -10 + 7 * (n_ % 4)), textcoords="offset points")
plt.axvline(eta2_null, ls=":", c="grey", label=f"null η² ≈ {eta2_null:.4f}")
plt.xlabel("Burst dependence among benign flows (η² vs. 1-minute capture block)"); plt.ylabel("Univariate separability |2·AUC−1|")
plt.title("Feature leakage audit (train split)"); plt.legend(fontsize=8, loc="lower right")
savefig("fig03_leakage_audit.png")

# %% [markdown]
# ## Shared evaluation helpers (used identically for every model)

# %%
def pick_threshold(y_true, score, fpr_budget=FPR_BUDGET):
    """Validation threshold sweep: highest recall with FPR <= budget (ties -> higher threshold)."""
    # sort by descending score; cumulative TP/FP give recall and FPR for every possible threshold
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y_true[order]
    tp = np.cumsum(t); fp = np.cumsum(1 - t)
    last = np.r_[s[1:] != s[:-1], True]            # evaluate only at distinct score values
    tpr = tp / max(t.sum(), 1); fpr = fp / max((1 - t).sum(), 1)
    ok = last & (fpr <= fpr_budget)
    # no threshold meets the budget -> flag nothing
    if not ok.any():
        return float(s[0]) + 1e-6
    k = np.where(ok)[0][np.argmax(tpr[ok])]
    return float(s[k])

def metrics(y_true, score, thr):
    """Threshold-free PR-AUC plus threshold-dependent metrics at the locked threshold."""
    # binary decision at the locked threshold
    pred = (score >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"pr_auc": average_precision_score(y_true, score) if y_true.any() else float("nan"),
            "precision": precision_score(y_true, pred, zero_division=0), "recall": recall_score(y_true, pred, zero_division=0),
            "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_true, pred, average="weighted", zero_division=0),
            "fpr": fp / max(fp + tn, 1), "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}

def time_inference(predict, Xs, reps=3):
    """Median wall-clock of scoring the whole set, reported as ms per 1,000 flows."""
    ts_ = []
    for _ in range(reps):
        t0 = time.perf_counter(); predict(Xs); ts_.append(time.perf_counter() - t0)
    return 1000 * np.median(ts_) / len(Xs) * 1000

# %% [markdown]
# ## Part B.1 — Logistic Regression (C tuned on validation, class_weight='balanced')

# %%
# grid over the inverse regularisation strength C; class_weight='balanced' re-weights the rare attack class
lr_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
lr_tune = []
for C in lr_grid:
    m = LogisticRegression(C=C, class_weight="balanced", max_iter=300, tol=1e-4)
    # fit on train, score PR-AUC on validation (test is never used for tuning)
    t0 = time.perf_counter(); m.fit(X["train"], y["train"]); fit_s = time.perf_counter() - t0
    ap = average_precision_score(y["val"], m.predict_proba(X["val"])[:, 1])
    lr_tune.append({"C": C, "val_pr_auc": ap, "fit_s": fit_s}); print(lr_tune[-1])
# keep the C with the best validation PR-AUC, then re-fit once more to time the final model
best_C = max(lr_tune, key=lambda r: r["val_pr_auc"])["C"]
t0 = time.perf_counter()
lr = LogisticRegression(C=best_C, class_weight="balanced", max_iter=300, tol=1e-4).fit(X["train"], y["train"])
lr_train_s = time.perf_counter() - t0
R["lr_tuning"] = lr_tune; R["lr_best_C"] = best_C

# %% [markdown]
# ## Part B.2 — HistGradientBoostingClassifier (depth / leaf size / learning rate tuned on validation)

# %%
# 2 x 2 x 2 grid: learning rate, tree depth (None = limited only by max_leaf_nodes) and minimum leaf size
hgb_grid = [dict(learning_rate=lr_, max_depth=d, min_samples_leaf=l)
            for lr_ in [0.05, 0.1] for d in [6, None] for l in [20, 200]]
hgb_tune = []
for g in hgb_grid:
    # 200 boosting rounds, no internal early stopping (it would carve its own random validation subset)
    m = HistGradientBoostingClassifier(max_iter=200 if not FAST else 50, early_stopping=False, max_leaf_nodes=63,
                                       class_weight="balanced", random_state=42, **g)
    # fit on train, score PR-AUC on validation
    t0 = time.perf_counter(); m.fit(X["train"], y["train"]); fit_s = time.perf_counter() - t0
    ap = average_precision_score(y["val"], m.predict_proba(X["val"])[:, 1])
    hgb_tune.append({**g, "val_pr_auc": ap, "fit_s": fit_s}); print(hgb_tune[-1])
# keep the best configuration; make_hgb() rebuilds it with any seed (used for the 3-seed table)
best_hgb = {k: v for k, v in max(hgb_tune, key=lambda r: r["val_pr_auc"]).items() if k in hgb_grid[0]}
def make_hgb(seed):
    return HistGradientBoostingClassifier(max_iter=200 if not FAST else 50, early_stopping=False, max_leaf_nodes=63,
                                          class_weight="balanced", random_state=seed, **best_hgb)
# final timed fit of the selected tree model
t0 = time.perf_counter(); hgb = make_hgb(42).fit(X["train"], y["train"]); hgb_train_s = time.perf_counter() - t0
R["hgb_tuning"] = [{k: (None if v is None else v) for k, v in r.items()} for r in hgb_tune]; R["hgb_best"] = best_hgb

# %%
# ---- Leakage ablation: re-train the tuned tree without the ablation group ----
if flagged:
    # column indices of all features except the ablation group
    keep_j = [j for j, c in enumerate(feat_keep) if c not in flagged]
    abl = make_hgb(42).fit(X["train"][:, keep_j], y["train"])
    R["ablation_flagged"] = {"features_removed": flagged,
        "test_pr_auc_with": average_precision_score(y["test"], hgb.predict_proba(X["test"])[:, 1]),
        "test_pr_auc_without": average_precision_score(y["test"], abl.predict_proba(X["test"][:, keep_j])[:, 1])}
    print(R["ablation_flagged"])

# %% [markdown]
# ## Part C — PyTorch residual MLP
# **Explicit architectural choice: pre-norm residual blocks** (`x + Dropout(W2·GELU(W1·LN(x)))`).
# Flow features are heavy-tailed and partly redundant; the identity path keeps gradients well-conditioned when the
# class-weighted loss produces large, rare gradients from attack samples, and lets the network fall back to a near-linear map
# when deeper features do not help. LayerNorm (not BatchNorm) is used so that a single flow can be scored without batch statistics.
# Training: AdamW + cosine-annealed LR, `BCEWithLogitsLoss(pos_weight = #neg/#pos)`, early stopping on validation PR-AUC with best-checkpoint restore.

# %%
class ResidualBlock(nn.Module):
    """Pre-norm residual MLP block: x + Dropout(Linear(GELU(Linear(LayerNorm(x)))))."""
    def __init__(self, d, expansion=2, p=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * expansion), nn.GELU(),
                                 nn.Dropout(p), nn.Linear(d * expansion, d))
        self.drop = nn.Dropout(p)
    def forward(self, x):
        return x + self.drop(self.net(x))

class PlainBlock(ResidualBlock):
    """Same block without the skip connection (used only for the ablation)."""
    def forward(self, x):
        return self.drop(self.net(x))

class FlowMLP(nn.Module):
    """Stem (Linear+LayerNorm+GELU) -> n residual blocks -> LayerNorm -> 1 logit."""
    def __init__(self, d_in, width=128, n_blocks=2, p=0.2, residual=True):
        super().__init__()
        Block = ResidualBlock if residual else PlainBlock
        self.stem = nn.Sequential(nn.Linear(d_in, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.Sequential(*[Block(width, 2, p) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)

def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

@torch.no_grad()
def mlp_scores(model, Xs, bs=65536):
    """Sigmoid scores in eval mode (dropout off), batched to bound memory."""
    model.eval()
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(Xs[i:i + bs]))).numpy() for i in range(0, len(Xs), bs)])

def train_mlp(seed, lr, wd, max_epochs=30, patience=5, bs=4096, residual=True, verbose=True):
    """AdamW + cosine LR, class-weighted BCE, early stopping on val PR-AUC; restores the best checkpoint."""
    torch.manual_seed(seed); np.random.seed(seed)
    Xt, yt = torch.from_numpy(X["train"]), torch.from_numpy(y["train"].astype(np.float32))
    Xv, yv = torch.from_numpy(X["val"]), torch.from_numpy(y["val"].astype(np.float32))
    pos_w = torch.tensor((yt == 0).sum().item() / (yt == 1).sum().item())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    model = FlowMLP(Xt.shape[1], residual=residual)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    gen = torch.Generator().manual_seed(seed)
    hist, best, best_state, bad = [], -1.0, None, 0
    t0 = time.perf_counter()
    for ep in range(max_epochs):
        model.train(); tot = 0.0
        for b in torch.randperm(len(Xt), generator=gen).split(bs):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xt[b]), yt[b]); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        sched.step()
        model.eval()
        with torch.no_grad():
            lv = torch.cat([model(Xv[i:i + 65536]) for i in range(0, len(Xv), 65536)])
            vloss = loss_fn(lv, yv).item()
        vap = average_precision_score(y["val"], torch.sigmoid(lv).numpy())
        hist.append({"epoch": ep + 1, "train_loss": tot / len(Xt), "val_loss": vloss, "val_pr_auc": vap})
        if verbose:
            print(f"seed {seed} ep {ep+1:2d} train {hist[-1]['train_loss']:.4f} val {vloss:.4f} valPR {vap:.5f}")
        if vap > best:
            best, bad = vap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}   # checkpoint in memory
        else:
            bad += 1
            if bad >= patience:
                break
    train_s = time.perf_counter() - t0
    model.load_state_dict(best_state)                                           # restore best epoch
    return model, hist, train_s, best

# %%
# ---- Tune lr and weight_decay on validation (seed 42) ----
EP = 4 if FAST else 30          # final runs: up to 30 epochs, early stopping patience 5
EP_TUNE = 3 if FAST else 10     # tuning runs: shorter budget to keep CPU time reasonable
mlp_tune = []
for lr_, wd in itertools.product([1e-3, 3e-3], [1e-4, 1e-2]):
    _, h, s, b = train_mlp(42, lr_, wd, max_epochs=EP_TUNE, verbose=False)
    mlp_tune.append({"lr": lr_, "weight_decay": wd, "val_pr_auc": b, "epochs_run": len(h), "train_s": s,
                     "curve": [r["val_pr_auc"] for r in h]})
    print(mlp_tune[-1])
best_mlp_hp = max(mlp_tune, key=lambda r: r["val_pr_auc"])
R["mlp_tuning"] = mlp_tune; R["mlp_best_hp"] = {"lr": best_mlp_hp["lr"], "weight_decay": best_mlp_hp["weight_decay"]}

# %%
# ---- Final MLP runs over 3 seeds with the tuned hyper-parameters ----
mlp_runs = {}
for seed in SEEDS:
    model, hist, train_s, _ = train_mlp(seed, best_mlp_hp["lr"], best_mlp_hp["weight_decay"], max_epochs=EP)
    mlp_runs[seed] = {"model": model, "hist": hist, "train_s": train_s}
R["mlp_params"] = n_params(mlp_runs[42]["model"])
R["mlp_history"] = {s: r["hist"] for s, r in mlp_runs.items()}
print("trainable parameters:", R["mlp_params"])

# %%
# ---- Ablation of the explicit choice: same model without skip connections ----
# compared with the residual model under the identical budget (seed 42, EP_TUNE epochs, tuned lr/wd)
_, h_plain, _, best_plain = train_mlp(42, best_mlp_hp["lr"], best_mlp_hp["weight_decay"], max_epochs=EP_TUNE, residual=False, verbose=False)
R["ablation_residual"] = {"budget_epochs": EP_TUNE, "val_pr_auc_residual": best_mlp_hp["val_pr_auc"], "val_pr_auc_plain": best_plain,
                          "val_pr_auc_curve_residual": best_mlp_hp["curve"], "val_pr_auc_curve_plain": [r["val_pr_auc"] for r in h_plain]}
print(R["ablation_residual"])

# %%
# ---- Learning curves (loss and validation PR-AUC per epoch, all seeds) ----
# left: weighted BCE on train and validation; right: validation PR-AUC with the restored epoch circled
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for seed, r in mlp_runs.items():
    h = pd.DataFrame(r["hist"])
    axs[0].plot(h["epoch"], h["train_loss"], label=f"train (seed {seed})")
    axs[0].plot(h["epoch"], h["val_loss"], ls="--", label=f"val (seed {seed})")
    axs[1].plot(h["epoch"], h["val_pr_auc"], marker="o", ms=3, label=f"seed {seed}")
    best_ep = h["val_pr_auc"].idxmax()
    axs[1].scatter(h.loc[best_ep, "epoch"], h.loc[best_ep, "val_pr_auc"], s=80, facecolors="none", edgecolors="k")
axs[0].set_title("Weighted BCE loss"); axs[0].set_xlabel("epoch"); axs[0].legend(fontsize=7)
axs[1].set_title("Validation PR-AUC (circle = restored checkpoint)"); axs[1].set_xlabel("epoch"); axs[1].legend(fontsize=7)
savefig("fig04_learning_curves.png")

# %% [markdown]
# ## Part C.3 — Validation-calibrated thresholds (same rule for every model)

# %%
# one scoring function per model (3 MLP seeds); every model is scored on val, test and shift
models = {"LogReg": lambda Xs: lr.predict_proba(Xs)[:, 1], "HGB": lambda Xs: hgb.predict_proba(Xs)[:, 1]}
for seed in SEEDS:
    models[f"MLP s{seed}"] = (lambda m: (lambda Xs: mlp_scores(m, Xs)))(mlp_runs[seed]["model"])
scores = {name: {s: f(X[s]) for s in ["val", "test", "shift"]} for name, f in models.items()}
# the operating threshold of each model is chosen on VALIDATION with the same rule, then frozen
thr = {name: pick_threshold(y["val"], sc["val"]) for name, sc in scores.items()}
R["thresholds"] = thr
print(thr)

# threshold sweep plot for the MLP (seed 42): precision / recall / FPR versus threshold on validation
sv = scores["MLP s42"]["val"]
grid = np.linspace(0.01, 0.999, 300)
rows_ = [metrics(y["val"], sv, t_) for t_ in grid]
plt.figure(figsize=(8, 4.2))
plt.plot(grid, [r_["recall"] for r_ in rows_], label="Recall")
plt.plot(grid, [r_["precision"] for r_ in rows_], label="Precision")
plt.plot(grid, [r_["fpr"] * 10 for r_ in rows_], label="FPR × 10")
plt.axvline(thr["MLP s42"], c="k", ls="--", label=f"locked thr = {thr['MLP s42']:.3f}")
plt.axvline(0.5, c="grey", ls=":", label="naive 0.5")
plt.xlabel("threshold"); plt.title("Validation threshold sweep (MLP, seed 42; FPR budget 1%)"); plt.legend(fontsize=8)
savefig("fig05_threshold_sweep.png")
R["mlp_at_0.5_vs_locked_val"] = {"at_0.5": metrics(y["val"], sv, 0.5), "locked": metrics(y["val"], sv, thr["MLP s42"])}

# %% [markdown]
# ## Part D.1 — Multi-seed test table (mean ± std) with compute cost

# %%
# HGB is re-fitted with the 3 seeds for a like-for-like table (its seed only changes the random 200k-row sample
# used to compute histogram bin edges, so its std is small); LogReg (lbfgs) is deterministic, so one fit is reported.
# re-fit HGB per seed and evaluate each at its own validation threshold
hgb_seed = {}
for seed in SEEDS:
    t0 = time.perf_counter(); m = make_hgb(seed).fit(X["train"], y["train"]); s_ = time.perf_counter() - t0
    sv_, st_ = m.predict_proba(X["val"])[:, 1], m.predict_proba(X["test"])[:, 1]
    t_ = pick_threshold(y["val"], sv_)
    hgb_seed[seed] = {"train_s": s_, "thr": t_, "test_scores": st_, "test": metrics(y["test"], st_, t_)}

def agg(rows):
    """mean and std over seeds for every metric key."""
    out = {}
    for k in rows[0]:
        v = np.array([r_[k] for r_ in rows], dtype=float)
        out[k] = (float(v.mean()), float(v.std()))
    return out

# inference latency on the full test set, same CPU and thread count for all models
infer = {"LogReg": time_inference(models["LogReg"], X["test"]), "HGB": time_inference(models["HGB"], X["test"]),
         "MLP": time_inference(models["MLP s42"], X["test"])}
# final table: mean ± std over seeds for every metric plus compute cost
table = {
    "LogReg": {**agg([metrics(y["test"], scores["LogReg"]["test"], thr["LogReg"])] * 3),
               "train_s": (lr_train_s, 0.0), "infer_ms_per_1k": (infer["LogReg"], 0.0), "params": X["train"].shape[1] + 1},
    "HGB": {**agg([hgb_seed[s]["test"] for s in SEEDS]), "train_s": agg([{"t": hgb_seed[s]["train_s"]} for s in SEEDS])["t"],
            "infer_ms_per_1k": (infer["HGB"], 0.0), "params": None},
    "MLP": {**agg([metrics(y["test"], scores[f"MLP s{s}"]["test"], thr[f"MLP s{s}"]) for s in SEEDS]),
            "train_s": agg([{"t": mlp_runs[s]["train_s"]} for s in SEEDS])["t"],
            "infer_ms_per_1k": (infer["MLP"], 0.0), "params": R["mlp_params"]},
}
R["test_table"] = table
# pretty-printed version of the table for the notebook output
cols = ["pr_auc", "precision", "recall", "macro_f1", "weighted_f1", "fpr", "train_s", "infer_ms_per_1k"]
pretty = pd.DataFrame({m: {c: f"{table[m][c][0]:.4f} ± {table[m][c][1]:.4f}" for c in cols} for m in table}).T
pretty["params"] = [table[m]["params"] for m in table]
display(pretty)

# %% [markdown]
# ### Session audit: Flow-ID continuations across the block boundary
# CICFlowMeter cuts a long TCP connection into consecutive flows (flow timeout 120 s), all with the same Flow ID (5-tuple).
# Such fragments can fall into neighbouring 1-minute blocks that belong to different splits. A test flow is marked
# **session-linked** when a training flow has the same Flow ID and starts within ±120 s of it; all models are then re-scored on
# the remaining **session-clean** test subset (same frozen thresholds) to measure how much this leakage inflates the test results.
# The held-out DDoS day is clean by construction (a different capture day).

# %%
SESSION_GAP_S = 120   # CICFlowMeter flow timeout: fragments of one connection start at most ~120 s apart

def session_linked(target, ref, gap_s=SESSION_GAP_S):
    """True for rows of split `target` whose Flow ID occurs in split `ref` within ±gap_s seconds."""
    t = df.iloc[idx[target]][["Flow ID", "start"]].reset_index(drop=True)
    t["row"] = np.arange(len(t))
    r = df.iloc[idx[ref]][["Flow ID", "start"]].rename(columns={"start": "ref_start"})
    t = t[t["Flow ID"].isin(set(r["Flow ID"]))]                    # only rows whose 5-tuple occurs in the other split
    m = pd.merge_asof(t.sort_values("start"), r.sort_values("ref_start"), left_on="start", right_on="ref_start",
                      by="Flow ID", direction="nearest")               # nearest occurrence of the same 5-tuple in time
    linked = np.zeros(len(idx[target]), dtype=bool)
    close = (m["start"] - m["ref_start"]).abs().dt.total_seconds() <= gap_s
    linked[m.loc[close, "row"].to_numpy()] = True
    return linked

linked_test = session_linked("test", "train")
clean = ~linked_test
R["session_audit"] = {
    "test_rows_linked_to_train": int(linked_test.sum()), "test_share_linked": float(linked_test.mean()),
    "test_attacks_linked": int((linked_test & (y["test"] == 1)).sum()),
    "test_attack_share_linked": float((linked_test & (y["test"] == 1)).sum() / (y["test"] == 1).sum()),
    "val_rows_linked_to_train": int(session_linked("val", "train").sum()),
    "clean_test_rows": int(clean.sum()), "clean_test_attacks": int(y["test"][clean].sum())}
print(R["session_audit"])

# re-score every model on the session-clean test subset at its frozen validation threshold
clean_rows = {"LogReg": [metrics(y["test"][clean], scores["LogReg"]["test"][clean], thr["LogReg"])] * 3,
              "MLP": [metrics(y["test"][clean], scores[f"MLP s{s}"]["test"][clean], thr[f"MLP s{s}"]) for s in SEEDS],
              "HGB": [metrics(y["test"][clean], hgb_seed[s]["test_scores"][clean], hgb_seed[s]["thr"]) for s in SEEDS]}
R["session_clean_test"] = {m: agg(v) for m, v in clean_rows.items()}
display(pd.DataFrame({m: {k: f"{R['session_clean_test'][m][k][0]:.4f} ± {R['session_clean_test'][m][k][1]:.4f}"
                          for k in ["pr_auc", "precision", "recall", "macro_f1", "fpr"]} for m in clean_rows}).T)

# %%
# ---- PR curves on test ----
plt.figure(figsize=(6.5, 5))
# one precision-recall curve per model on the test split
for name in ["LogReg", "HGB", "MLP s42"]:
    p, r_, _ = precision_recall_curve(y["test"], scores[name]["test"])
    plt.plot(r_, p, label=f"{name} (AP={average_precision_score(y['test'], scores[name]['test']):.4f})")
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.ylim(0.5, 1.01); plt.legend(); plt.title("Precision-recall curves, test split")
savefig("fig06_pr_curves.png")

# %% [markdown]
# ## Part D.2 — Regime-shift check on the held-out Friday-afternoon DDoS capture
# DDoS (LOIT) never appears in train/val/test. Models and thresholds are frozen; we measure how much detection survives.

# %%
# evaluate frozen models + frozen thresholds on in-distribution test and on the held-out DDoS day
shift = {}
for name in models:
    shift[name] = {"test": metrics(y["test"], scores[name]["test"], thr[name]),
                   "shift": metrics(y["shift"], scores[name]["shift"], thr[name])}
# MLP numbers are aggregated over the 3 seeds
shift_tbl = {"LogReg": shift["LogReg"], "HGB": shift["HGB"],
             "MLP": {k: agg([shift[f"MLP s{s}"][k] for s in SEEDS]) for k in ["test", "shift"]}}
R["shift"] = {"LogReg": shift["LogReg"], "HGB": shift["HGB"], "MLP_mean_std": shift_tbl["MLP"]}
for m in shift_tbl:
    g = lambda part, k: shift_tbl[m][part][k] if m != "MLP" else shift_tbl[m][part][k][0]
    print(f"{m:7s} PR-AUC test {g('test','pr_auc'):.4f} -> shift {g('shift','pr_auc'):.4f} | recall {g('test','recall'):.4f} -> {g('shift','recall'):.4f} | FPR {g('test','fpr'):.4f} -> {g('shift','fpr'):.4f}")

# bar chart: test vs shift for PR-AUC, recall and FPR (MLP error bar = std over seeds)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.8))
for ax, k, title in zip(axs, ["pr_auc", "recall", "fpr"], ["PR-AUC", "Recall @ locked thr", "FPR @ locked thr"]):
    names = list(shift_tbl)
    t_ = [shift_tbl[m]["test"][k] if m != "MLP" else shift_tbl[m]["test"][k][0] for m in names]
    s_ = [shift_tbl[m]["shift"][k] if m != "MLP" else shift_tbl[m]["shift"][k][0] for m in names]
    e_ = [0 if m != "MLP" else shift_tbl[m]["shift"][k][1] for m in names]
    xx = np.arange(len(names))
    ax.bar(xx - 0.2, t_, 0.4, label="in-distribution test", color="#3b6ea5")
    ax.bar(xx + 0.2, s_, 0.4, yerr=e_, label="held-out DDoS day", color="#d08c3b", capsize=3)
    ax.set_xticks(xx); ax.set_xticklabels(names); ax.set_title(title)
axs[0].legend(fontsize=8)
savefig("fig07_shift.png")

# %% [markdown]
# ## Part D.3 — Confusion matrices and error analysis

# %%
# binary test predictions at the locked thresholds (MLP: seed 42) and their confusion matrices
pred = {name: (scores[name]["test"] >= thr[name]).astype(int) for name in ["LogReg", "HGB", "MLP s42"]}
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, name in zip(axs, pred):
    cm = confusion_matrix(y["test"], pred[name])
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["BENIGN", "ATTACK"], yticklabels=["BENIGN", "ATTACK"])
    ax.set_title(name); ax.set_xlabel("predicted"); ax.set_ylabel("true")
savefig("fig08_confusion_matrices.png")

# per-attack-type recall (which attacks are missed as BENIGN)
per_cls = pd.DataFrame({name: pd.Series(pred[name] == y["test"]).groupby(lab["test"]).mean() for name in pred})
per_cls["support"] = pd.Series(lab["test"]).value_counts()
per_cls = per_cls.sort_values("support")
R["per_class_test"] = per_cls.to_dict(orient="index")
display(per_cls)
plt.figure(figsize=(7, 5))
sns.heatmap(per_cls[list(pred)], annot=True, fmt=".3f", cmap="RdYlGn", vmin=0, vmax=1,
            yticklabels=[f"{i} (n={n:,})" for i, n in per_cls["support"].items()])
plt.title("Per-class accuracy on test (BENIGN row = 1 − FPR)")
savefig("fig09_per_class.png")

# %%
# ---- Error case 1: rare / low-support attacks predicted BENIGN ----
# geometry check: distance of missed attacks to their nearest benign vs nearest same-class TRAIN flow (scaled space)
# raw (unscaled) test rows, used to describe errors in original units
raw_test = df.iloc[idx["test"]].reset_index(drop=True)
KEY = ["Flow Duration", "Total Fwd Packets", "Total Backward Packets", "Total Length of Fwd Packets",
       "Flow Packets/s", "Init_Win_bytes_forward", "Init_Win_bytes_backward"]
mlp_pred = pred["MLP s42"]
# attacks that the MLP labels BENIGN, counted per attack type
missed = (y["test"] == 1) & (mlp_pred == 0)
miss_by_cls = pd.Series(lab["test"][missed]).value_counts()
rng = np.random.default_rng(0)
# nearest-neighbour index over a 200k sample of benign TRAIN flows (scaled feature space)
ben_tr = rng.choice(np.where(y["train"] == 0)[0], size=min(200_000, int((y["train"] == 0).sum())), replace=False)
nn_ben = NearestNeighbors(n_neighbors=1).fit(X["train"][ben_tr])
case1 = {}
for c in miss_by_cls.index[:4]:
    mi = np.where(missed & (lab["test"] == c))[0]
    hi = np.where(~missed & (lab["test"] == c))[0]
    # nearest training flow of the same attack type, to compare distances
    same_tr = np.where(lab["train"] == c)[0]
    if len(same_tr) == 0:
        case1[c] = {"missed": int(len(mi)), "note": "class absent from train"}; continue
    nn_same = NearestNeighbors(n_neighbors=1).fit(X["train"][same_tr])
    d_b = nn_ben.kneighbors(X["test"][mi])[0].ravel(); d_s = nn_same.kneighbors(X["test"][mi])[0].ravel()
    case1[c] = {"missed": int(len(mi)), "detected": int(len(hi)), "train_support": int(len(same_tr)),
                "median_dist_to_benign": float(np.median(d_b)), "median_dist_to_same_class": float(np.median(d_s)),
                "frac_closer_to_benign": float((d_b < d_s).mean()),
                "median_score_missed": float(np.median(scores["MLP s42"]["test"][mi]))}
R["case1_missed_attacks"] = {"missed_by_class": miss_by_cls.to_dict(), "geometry": case1}
display(pd.DataFrame(case1).T)
if len(miss_by_cls):
    display(raw_test.loc[np.where(missed & (lab["test"] == miss_by_cls.index[0]))[0][:5], KEY + ["Destination Port", "Label"]])

# %%
# ---- Error case 2: benign flows that raise false alarms ----
# masks for false positives, true negatives and true positives of the MLP on test
fp_mask = (y["test"] == 0) & (mlp_pred == 1)
tn_mask = (y["test"] == 0) & (mlp_pred == 0)
tp_mask = (y["test"] == 1) & (mlp_pred == 1)
# median raw feature values of each group: what does a typical false alarm look like?
prof = pd.DataFrame({"false positives": raw_test.loc[fp_mask, KEY].median(),
                     "true negatives (benign)": raw_test.loc[tn_mask, KEY].median(),
                     "true positives (attacks)": raw_test.loc[tp_mask, KEY].median()})
# where false alarms go (destination port) and whether they cluster in a few capture minutes
fp_ports = raw_test.loc[fp_mask, "Destination Port"].value_counts().head(5)
fp_blocks = raw_test.loc[fp_mask, "block"].value_counts()
R["case2_false_positives"] = {"n_fp": int(fp_mask.sum()), "median_profile": prof.to_dict(),
                              "top_dst_ports": {int(k): int(v) for k, v in fp_ports.items()},
                              "share_in_top5_blocks": float(fp_blocks.head(5).sum() / max(fp_mask.sum(), 1)),
                              "top_blocks": fp_blocks.head(5).to_dict()}
display(prof); print("top destination ports of FPs:", fp_ports.to_dict()); print("FP share in 5 busiest blocks:", R["case2_false_positives"]["share_in_top5_blocks"])
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
# distributions of packet rate and duration for TN / FP / TP (log10 scale, Inf removed)
for ax, c in zip(axs, ["Flow Packets/s", "Flow Duration"]):
    for m_, name, col in [(tn_mask, "benign TN", "#3b6ea5"), (fp_mask, "benign FP", "#c0392b"), (tp_mask, "attack TP", "#7f8c8d")]:
        v = pd.to_numeric(raw_test.loc[m_, c], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        v = np.log10(v.clip(lower=0) + 1)
        ax.hist(v, bins=60, density=True, histtype="step", lw=1.5, label=name, color=col)
    ax.set_xlabel(f"log10({c} + 1)"); ax.legend(fontsize=8)
axs[0].set_title("False alarms sit in the high-rate tail"); axs[1].set_title("…and in the short-duration region")
savefig("fig10_false_positive_profile.png")

# %%
# ---- Error case 3: MLP and HGB disagree ----
p_m, p_h = pred["MLP s42"], pred["HGB"]
# test flows where the two models give different decisions, broken down by true class
dis = p_m != p_h
dis_tbl = pd.crosstab(pd.Series(lab["test"][dis], name="true class"),
                      pd.Series(np.where(p_m[dis] == y["test"][dis], "MLP right / HGB wrong", "HGB right / MLP wrong"), name=""))
R["case3_disagreement"] = {"n_disagree": int(dis.sum()), "table": dis_tbl.to_dict(orient="index")}
display(dis_tbl)
# show the disagreements with the largest score gap (either direction), with key features and both scores
ex = raw_test.loc[dis, KEY + ["Label"]].copy()
ex["MLP score"] = scores["MLP s42"]["test"][dis]; ex["HGB score"] = scores["HGB"]["test"][dis]
ex["gap"] = (ex["MLP score"] - ex["HGB score"]).abs()
R["case3_examples"] = ex.sort_values("gap", ascending=False).head(6).astype({"Label": str}).to_dict(orient="records")
display(ex.sort_values("gap", ascending=False).head(6))

# %%
# ---- Persist every reported number ----
def to_jsonable(o):
    if isinstance(o, dict): return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    return o
with open(os.path.join(OUT, "results.json"), "w") as fh:
    json.dump(to_jsonable(R), fh, indent=1, default=str)
print("saved", os.path.join(OUT, "results.json"))
