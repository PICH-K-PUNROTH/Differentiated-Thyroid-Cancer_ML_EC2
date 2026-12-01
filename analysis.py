"""Thyroid cancer recurrence: cleaning, EDA, feature selection, model comparison, stacking.
Run:  python analysis.py   (expects Thyroid_Diff.csv next to it; writes fig/, deploy/, results.json)
"""
import json, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
import joblib

warnings.filterwarnings("ignore")
SEED = 42
os.makedirs("fig", exist_ok=True)
os.makedirs("deploy", exist_ok=True)
R = {}  # everything we report goes here

# ---------- palette (validated categorical order) + text tokens ----------
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
C_NO, C_YES = PAL[0], PAL[1]          # No recurrence = blue, Recurrence = orange everywhere
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlecolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})

def save(fig, name):
    fig.savefig(f"fig/{name}.png", facecolor="white")
    plt.close(fig)

def style_grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)

# ---------- 1. LOAD + AUDIT ----------
raw = pd.read_csv("Thyroid_Diff.csv")
R["raw_rows"], R["raw_cols"] = raw.shape
R["missing_total"] = int(raw.isna().sum().sum())
R["duplicates"] = int(raw.duplicated().sum())
R["blank_strings"] = int((raw.select_dtypes("object").apply(lambda s: s.astype(str).str.strip() == "")).sum().sum())
# whitespace / case inconsistencies
cat_cols_raw = [c for c in raw.columns if raw[c].dtype == object or str(raw[c].dtype) == "str"]
R["whitespace_issues"] = int(sum((raw[c] != raw[c].str.strip()).sum() for c in cat_cols_raw))

df = raw.copy()
df.columns = [c.strip().replace(" ", "_") for c in df.columns]
df = df.rename(columns={"Hx_Radiothreapy": "Hx_Radiotherapy"})      # fix typo in header
df["Pathology"] = df["Pathology"].replace({"Hurthel cell": "Hurthle cell"})
for c in df.select_dtypes(exclude="number").columns:
    df[c] = df[c].str.strip()
df = df.drop_duplicates().reset_index(drop=True)
R["clean_rows"] = len(df)

q1, q3 = df.Age.quantile([.25, .75]); iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
out_mask = (df.Age < lo) | (df.Age > hi)
R["age_outliers"] = int(out_mask.sum()); R["age_fence"] = [float(lo), float(hi)]
R["age_outlier_values"] = sorted(df.Age[out_mask].tolist())
R["age_range"] = [int(df.Age.min()), int(df.Age.max())]

TARGET = "Recurred"
df["y"] = (df[TARGET] == "Yes").astype(int)
y = df["y"]
R["class_counts"] = {"No": int((y == 0).sum()), "Yes": int((y == 1).sum())}
cat_all = [c for c in df.columns if c not in ("Age", TARGET, "y")]
# ordered display orders
ORDER = {"Risk": ["Low", "Intermediate", "High"],
         "Response": ["Excellent", "Indeterminate", "Biochemical Incomplete", "Structural Incomplete"],
         "Stage": ["I", "II", "III", "IVA", "IVB"],
         "T": ["T1a", "T1b", "T2", "T3a", "T3b", "T4a", "T4b"], "N": ["N0", "N1a", "N1b"], "M": ["M0", "M1"]}
df.to_csv("deploy/thyroid_clean.csv", index=False)

# ---------- 2. IT CHARTS : data quality ----------
fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1, 1.1]})
ax = axes[0]
miss = raw.isna().sum().sort_values()
ax.barh(miss.index, miss.values, color=PAL[2], height=.6)
for i, v in enumerate(miss.values):
    ax.text(v + .02, i, str(int(v)), va="center", color=INK, fontsize=8)
ax.set_xlim(0, 1); ax.set_title("Missing values per column"); ax.tick_params(axis="y", labelsize=8)
ax.set_xlabel("Count of missing cells")
ax = axes[1]
labels = ["Rows kept", "Duplicates\nremoved"]; vals = [R["clean_rows"], R["duplicates"]]
b = ax.bar(labels, vals, color=[PAL[0], PAL[3]], width=.55)
for r_, v in zip(b, vals):
    ax.text(r_.get_x() + r_.get_width() / 2, v + 5, str(v), ha="center", color=INK, fontweight="bold")
ax.set_title("Duplicate records"); ax.set_ylim(0, max(vals) * 1.15); style_grid(ax)
ax = axes[2]
bp = ax.boxplot([df.Age[y == 0], df.Age[y == 1]], vert=True, patch_artist=True, widths=.5,
                tick_labels=["No recurrence", "Recurrence"], flierprops=dict(marker="o", ms=5, mfc=PAL[7], mec="white"))
for p_, c in zip(bp["boxes"], [C_NO, C_YES]):
    p_.set_facecolor(c); p_.set_alpha(.85)
for m in bp["medians"]: m.set_color(INK); m.set_linewidth(2)
for i, g in enumerate([df.Age[y == 0], df.Age[y == 1]]):
    ax.text(i + 1, 90, f"n={len(g)}\nmedian={g.median():.0f}", ha="center", fontsize=8, color=INK)
ax.set_ylim(10, 98); ax.set_title("Age outliers (red dots)"); ax.set_ylabel("Age (years)"); style_grid(ax)
fig.suptitle("Data quality audit", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.03)
fig.tight_layout(); save(fig, "it01_data_quality")

# ---------- IT: target + age distribution ----------
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axes[0]
cnt = [R["class_counts"]["No"], R["class_counts"]["Yes"]]
b = ax.bar(["No recurrence", "Recurrence"], cnt, color=[C_NO, C_YES], width=.55)
for r_, v in zip(b, cnt):
    ax.text(r_.get_x() + r_.get_width() / 2, v + 4, f"{v}\n({v / sum(cnt):.1%})", ha="center", color=INK, fontsize=10, fontweight="bold")
ax.set_ylim(0, max(cnt) * 1.2); ax.set_title("Target distribution (class balance)"); ax.set_ylabel("Patients"); style_grid(ax)
ax = axes[1]
bins = np.arange(10, 90, 5)
h0, _ = np.histogram(df.Age[y == 0], bins); h1, _ = np.histogram(df.Age[y == 1], bins)
w = 2.1; ctr = bins[:-1] + 2.5
ax.bar(ctr - w / 2, h0, w, color=C_NO, label="No recurrence"); ax.bar(ctr + w / 2, h1, w, color=C_YES, label="Recurrence")
for x_, a_, b_ in zip(ctr, h0, h1):
    if a_: ax.text(x_ - w / 2, a_ + .6, str(a_), ha="center", fontsize=7, color=INK)
    if b_: ax.text(x_ + w / 2, b_ + .6, str(b_), ha="center", fontsize=7, color=INK)
xs = np.linspace(12, 85, 200)
for g, c in [(df.Age[y == 0], C_NO), (df.Age[y == 1], C_YES)]:
    ax.plot(xs, stats.gaussian_kde(g)(xs) * len(g) * 5, color=c, lw=2)
ax.set_title("Age distribution by outcome (5-year bins + density)"); ax.set_xlabel("Age (years)"); ax.set_ylabel("Patients")
ax.legend(frameon=False); style_grid(ax)
fig.tight_layout(); save(fig, "it02_target_age_distribution")

# ---------- IT: categorical distributions grid ----------
fig, axes = plt.subplots(3, 5, figsize=(15, 9.2))
for ax, c in zip(axes.flat, cat_all):
    order = ORDER.get(c, df[c].value_counts().index.tolist())
    vc = df[c].value_counts().reindex(order)
    cols = [PAL[i % 8] for i in range(len(vc))]
    ax.bar(range(len(vc)), vc.values, color=cols, width=.7)
    for i, v in enumerate(vc.values):
        ax.text(i, v + vc.max() * .02, str(v), ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(vc)))
    long_ = max(len(t) for t in vc.index) > 9
    ax.set_xticklabels(list(vc.index), fontsize=7, rotation=35 if long_ else 0, ha="right" if long_ else "center")
    ax.set_title(c.replace("_", " "), fontsize=10); ax.set_ylim(0, vc.max() * 1.18); style_grid(ax)
for ax in list(axes.flat)[len(cat_all):]:
    ax.axis("off")
fig.suptitle("Distribution of every categorical feature (count labels, one color per category)", x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=1.0)
fig.tight_layout(); save(fig, "it03_categorical_distributions")

# ---------- 3. FEATURE SELECTION ----------
def cramers_v(a, b):
    ct = pd.crosstab(a, b); chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum(); phi2 = chi2 / n; r, k = ct.shape
    phi2c = max(0, phi2 - (k - 1) * (r - 1) / (n - 1)); rc = r - (r - 1) ** 2 / (n - 1); kc = k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2c / max(1e-9, min(kc - 1, rc - 1))))

age_bin = pd.qcut(df.Age, 5, duplicates="drop").astype(str)
rows = []
Xo = pd.DataFrame({c: pd.factorize(df[c])[0] for c in cat_all}); Xo["Age"] = pd.factorize(age_bin)[0]
mi = mutual_info_classif(Xo, y, discrete_features=True, random_state=SEED); mi = dict(zip(Xo.columns, mi))
for c in ["Age"] + cat_all:
    if c == "Age":
        p = stats.mannwhitneyu(df.Age[y == 0], df.Age[y == 1]).pvalue; v = cramers_v(age_bin, df[TARGET]); test = "Mann-Whitney U"
    else:
        ct = pd.crosstab(df[c], y); p = stats.chi2_contingency(ct)[1]
        if ct.shape[0] == 2 and (ct.values < 5).any():
            p = stats.fisher_exact(ct.values)[1]
        v = cramers_v(df[c], df[TARGET]); test = "Chi-square/Fisher"
    rows.append(dict(feature=c, test=test, p_value=float(p), cramers_v=v, mutual_info=float(mi[c])))
fs = pd.DataFrame(rows).sort_values("mutual_info", ascending=False).reset_index(drop=True)
fs["significant"] = fs.p_value < 0.05
fs.to_csv("deploy/feature_selection.csv", index=False)
R["feature_table"] = fs.round(4).to_dict("records")
selected = fs.loc[fs.significant, "feature"].tolist()
dropped = fs.loc[~fs.significant, "feature"].tolist()
R["selected_by_stats"], R["dropped_by_stats"] = selected, dropped

# feature groups for colors
GROUP = {"Age": "Patient profile", "Gender": "Patient profile", "Smoking": "Patient profile", "Hx_Smoking": "Patient profile",
         "Hx_Radiotherapy": "Patient profile", "Thyroid_Function": "Clinical exam", "Physical_Examination": "Clinical exam",
         "Adenopathy": "Clinical exam", "Pathology": "Tumour biology", "Focality": "Tumour biology", "Risk": "Staging & risk",
         "T": "Staging & risk", "N": "Staging & risk", "M": "Staging & risk", "Stage": "Staging & risk", "Response": "Treatment response"}
GCOL = {"Patient profile": PAL[0], "Clinical exam": PAL[2], "Tumour biology": PAL[6], "Staging & risk": PAL[1], "Treatment response": PAL[7]}

fig, axes = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1, 1]})
s = fs.sort_values("mutual_info")
ax = axes[0]
ax.barh(s.feature.str.replace("_", " "), s.mutual_info, color=[GCOL[GROUP[f]] for f in s.feature], height=.7)
for i, v in enumerate(s.mutual_info):
    ax.text(v + .003, i, f"{v:.3f}", va="center", fontsize=8, color=INK)
ax.set_title("Mutual information with recurrence"); ax.set_xlabel("Mutual information (nats)")
ax.set_xlim(0, s.mutual_info.max() * 1.18); style_grid(ax, "x")
ax = axes[1]
s2 = fs.sort_values("cramers_v")
ax.barh(s2.feature.str.replace("_", " "), s2.cramers_v, color=[GCOL[GROUP[f]] for f in s2.feature], height=.7)
for i, (v, p) in enumerate(zip(s2.cramers_v, s2.p_value)):
    ax.text(v + .01, i, f"{v:.2f}" + ("" if p < .05 else "  (p>0.05)"), va="center", fontsize=8, color=INK)
ax.set_title("Association strength (Cramer's V)"); ax.set_xlabel("Cramer's V (0 = none, 1 = perfect)"); ax.set_xlim(0, 1.05); style_grid(ax, "x")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GCOL.values()]
fig.legend(handles, GCOL.keys(), loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.5, -.04))
fig.tight_layout(); save(fig, "it04_feature_relevance")

# Cramer's V heat-map between features and target
names = ["Age(bin)"] + cat_all + [TARGET]
M = pd.DataFrame(index=names, columns=names, dtype=float)
ser = {"Age(bin)": age_bin, **{c: df[c] for c in cat_all}, TARGET: df[TARGET]}
for a in names:
    for b_ in names:
        M.loc[a, b_] = 1.0 if a == b_ else cramers_v(ser[a], ser[b_])
fig, ax = plt.subplots(figsize=(9.5, 8))
im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
lab = [n.replace("_", " ") for n in names]
ax.set_xticklabels(lab, rotation=60, ha="right", fontsize=8); ax.set_yticklabels(lab, fontsize=8)
for i in range(len(names)):
    for j in range(len(names)):
        v = M.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > .55 else INK)
cb = fig.colorbar(im, ax=ax, fraction=.04); cb.set_label("Cramer's V")
ax.set_title("Association heat-map (all feature pairs, incl. target)")
for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout(); save(fig, "it05_association_heatmap")
R["stage_vs_T"] = float(M.loc["Stage", "T"]); R["stage_vs_N"] = float(M.loc["Stage", "N"]); R["stage_vs_M"] = float(M.loc["Stage", "M"])
R["risk_vs_Response"] = float(M.loc["Risk", "Response"])

# ---------- 4. MODELLING ----------
def make_prep(cols):
    cats = [c for c in cols if c != "Age"]
    tr = []
    if "Age" in cols: tr.append(("age", StandardScaler(), ["Age"]))
    if cats: tr.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cats))
    return ColumnTransformer(tr)

def models(cols):
    P = lambda clf: Pipeline([("prep", make_prep(cols)), ("clf", clf)])
    return {
        "Logistic Regression": P(LogisticRegression(max_iter=2000, class_weight="balanced")),
        "KNN": P(KNeighborsClassifier()),
        "SVM (RBF)": P(SVC(probability=True, class_weight="balanced", random_state=SEED)),
        "Decision Tree": P(DecisionTreeClassifier(class_weight="balanced", random_state=SEED)),
        "Random Forest": P(RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", random_state=SEED)),
        "Gradient Boosting": P(GradientBoostingClassifier(random_state=SEED)),
    }

SC = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
all_cols = ["Age"] + cat_all

# feature-set comparison (all vs statistically selected) using the same CV
Xtr_all, Xte_all, ytr, yte = train_test_split(df[all_cols], y, test_size=.2, stratify=y, random_state=SEED)
R["train_rows"], R["test_rows"] = len(Xtr_all), len(Xte_all)
R["test_pos"] = int(yte.sum())
fsets = {"All 16 features": all_cols, "Statistically selected": [c for c in all_cols if c in selected],
         "Selected, no Response (sensitivity)": [c for c in all_cols if c in selected and c != "Response"]}
fs_cmp = {}
for name, cols in fsets.items():
    r = []
    for mn in ("Logistic Regression", "Random Forest", "Gradient Boosting"):
        cvr = cross_validate(models(cols)[mn], Xtr_all[cols], ytr, cv=cv, scoring="f1", n_jobs=-1)
        r.append(cvr["test_score"].mean())
    fs_cmp[name] = float(np.mean(r))
R["featureset_cv_f1"] = fs_cmp
R["featureset_cols"] = fsets
# rule: use the selected set unless it is clearly worse than all features
use_selected = fs_cmp["Statistically selected"] >= fs_cmp["All 16 features"] - 0.005
FEATS = fsets["Statistically selected"] if use_selected else all_cols
R["final_features"] = FEATS; R["use_selected"] = bool(use_selected)
Xtr, Xte = Xtr_all[FEATS], Xte_all[FEATS]

fig, ax = plt.subplots(figsize=(8, 3.6))
names_ = list(fs_cmp); vals_ = [fs_cmp[n] for n in names_]
b = ax.bar(names_, vals_, color=[PAL[0], PAL[2], PAL[3]], width=.55)
for r_, v in zip(b, vals_):
    ax.text(r_.get_x() + r_.get_width() / 2, v + .005, f"{v:.3f}", ha="center", fontweight="bold", color=INK)
ax.set_ylim(min(vals_) - .08, 1.0); ax.set_ylabel("Mean CV F1 (3 models)"); ax.set_title("Does feature selection hurt? (5-fold x 3 repeats, training data)")
style_grid(ax); fig.tight_layout(); save(fig, "it06_featureset_compare")

# --- baseline comparison of 6 models
base = models(FEATS); rows = []; cvres = {}
for n, m in base.items():
    r = cross_validate(m, Xtr, ytr, cv=cv, scoring=SC, n_jobs=-1)
    cvres[n] = {k: (float(r[f"test_{k}"].mean()), float(r[f"test_{k}"].std())) for k in SC}
R["baseline_cv"] = cvres
rank = sorted(cvres, key=lambda n: (cvres[n]["f1"][0], cvres[n]["recall"][0]), reverse=True)
R["baseline_rank"] = rank
top3 = rank[:3]; R["top3"] = top3

# test-set score for every baseline model too
def test_metrics(m, X, yy):
    p = m.predict(X); pr = m.predict_proba(X)[:, 1]
    return dict(accuracy=accuracy_score(yy, p), precision=precision_score(yy, p), recall=recall_score(yy, p),
                f1=f1_score(yy, p), roc_auc=roc_auc_score(yy, pr))
base_test = {}
for n, m in base.items():
    m.fit(Xtr, ytr); base_test[n] = {k: float(v) for k, v in test_metrics(m, Xte, yte).items()}
R["baseline_test"] = base_test

# --- grid search on the top 3
GRIDS = {
    "Logistic Regression": {"clf__C": [0.1, 0.5, 1, 5, 10]},
    "KNN": {"clf__n_neighbors": [3, 5, 7, 9, 11], "clf__weights": ["uniform", "distance"]},
    "SVM (RBF)": {"clf__C": [0.5, 1, 5, 10], "clf__gamma": ["scale", 0.05, 0.01]},
    "Decision Tree": {"clf__max_depth": [3, 4, 5, 7, None], "clf__min_samples_leaf": [1, 3, 5]},
    "Random Forest": {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 5, 8], "clf__min_samples_leaf": [1, 2]},
    "Gradient Boosting": {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.05, 0.1], "clf__max_depth": [2, 3]},
}
tuned, best_params, tuned_cv, tuned_test = {}, {}, {}, {}
for n in top3:
    gs = GridSearchCV(base[n], GRIDS[n], scoring="f1", cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1, refit=True)
    gs.fit(Xtr, ytr)
    tuned[n] = gs.best_estimator_; best_params[n] = {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}
    r = cross_validate(gs.best_estimator_, Xtr, ytr, cv=cv, scoring=SC, n_jobs=-1)
    tuned_cv[n] = {k: (float(r[f"test_{k}"].mean()), float(r[f"test_{k}"].std())) for k in SC}
    tuned_test[n] = {k: float(v) for k, v in test_metrics(gs.best_estimator_, Xte, yte).items()}
R["best_params"] = {n: {k: (v if not isinstance(v, (np.integer, np.floating)) else v.item()) for k, v in d.items()} for n, d in best_params.items()}
R["tuned_cv"], R["tuned_test"] = tuned_cv, tuned_test

# --- stacking (meta-classifier)
from sklearn.base import clone
stack = StackingClassifier(estimators=[(n, clone(tuned[n])) for n in top3],
                           final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"),
                           cv=5, stack_method="predict_proba", passthrough=False, n_jobs=-1)
r = cross_validate(stack, Xtr, ytr, cv=cv, scoring=SC, n_jobs=1)
stack_cv = {k: (float(r[f"test_{k}"].mean()), float(r[f"test_{k}"].std())) for k in SC}
stack.fit(Xtr, ytr)
stack_test = {k: float(v) for k, v in test_metrics(stack, Xte, yte).items()}
R["stack_cv"], R["stack_test"] = stack_cv, stack_test
meta = stack.final_estimator_
R["meta_coefs"] = {n: float(c) for n, c in zip(top3, meta.coef_[0])}; R["meta_intercept"] = float(meta.intercept_[0])

# final choice: best CV F1 (recall as tie-break); test set is only used to report
cands = {**{f"{n} (tuned)": v for n, v in tuned_cv.items()}, "Stacking meta-classifier": stack_cv}
final_name = max(cands, key=lambda n: (round(cands[n]["f1"][0], 3), cands[n]["recall"][0]))
R["final_name"] = final_name
cm_all = {}
test_all = {**{f"{n} (tuned)": v for n, v in tuned_test.items()}, "Stacking meta-classifier": stack_test}
fitted = {**{f"{n} (tuned)": tuned[n] for n in top3}, "Stacking meta-classifier": stack}
for n, m in fitted.items():
    cm_all[n] = confusion_matrix(yte, m.predict(Xte)).tolist()
R["confusion"] = cm_all

# ---------- IT charts: model comparison ----------
MET = ["accuracy", "precision", "recall", "f1", "roc_auc"]
MLAB = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
def grouped(ax, data, title, order, colors):
    x = np.arange(len(MET)); w = .8 / len(order)
    for i, n in enumerate(order):
        vals = [data[n][m] if not isinstance(data[n][m], tuple) else data[n][m][0] for m in MET]
        bars = ax.bar(x + i * w - .4 + w / 2, vals, w * .92, color=colors[i], label=n)
        for bx, v in zip(bars, vals):
            ax.text(bx.get_x() + bx.get_width() / 2, v + .006, f"{v:.3f}", ha="center", fontsize=6.5, color=INK, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(MLAB); ax.set_ylim(.5, 1.1); ax.set_yticks(np.arange(.5, 1.01, .1)); ax.set_title(title); style_grid(ax)

fig, ax = plt.subplots(figsize=(11, 4.6))
grouped(ax, cvres, "Step 1 - six candidate models, 5-fold x 3 repeated CV on training data (mean)", list(cvres), PAL[:6])
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), fontsize=8)
fig.tight_layout(); save(fig, "it07_baseline_cv")

fig, ax = plt.subplots(figsize=(11, 4.6))
order = list(test_all)
grouped(ax, test_all, "Step 2 - tuned top-3 models vs stacking meta-classifier, hold-out test set", order, [PAL[0], PAL[2], PAL[6], PAL[1]])
ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.1), fontsize=8)
fig.tight_layout(); save(fig, "it08_final_test_comparison")

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
for ax, (n, cm) in zip(axes, cm_all.items()):
    cm = np.array(cm)
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum(1).max())
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16, fontweight="bold", color="white" if cm[i, j] > cm.max() * .55 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["No", "Yes"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["No", "Yes"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(n.replace(" (tuned)", "\n(tuned)").replace("Stacking ", "Stacking\n"), fontsize=9)
    for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout(); save(fig, "it09_confusion_matrices")

fig, ax = plt.subplots(figsize=(6.2, 5))
for (n, m), c in zip(fitted.items(), [PAL[0], PAL[2], PAL[6], PAL[1]]):
    fpr, tpr, _ = roc_curve(yte, m.predict_proba(Xte)[:, 1]); a = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
    ax.plot(fpr, tpr, color=c, lw=2.2 if "Stack" in n else 1.6, label=f"{n}  (AUC {a:.3f})")
ax.plot([0, 1], [0, 1], color="#c2c2c2", ls="--")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.set_title("ROC curves (hold-out test set)")
ax.legend(frameon=False, fontsize=7.5, loc="lower right"); style_grid(ax, "both")
fig.tight_layout(); save(fig, "it10_roc")

# ---------- permutation importance of the final model ----------
final_model_split = fitted[final_name]
from sklearn.inspection import permutation_importance
pi = permutation_importance(final_model_split, Xte, yte, scoring="f1", n_repeats=30, random_state=SEED, n_jobs=-1)
pim = pd.Series(pi.importances_mean, index=FEATS).sort_values()
R["perm_importance"] = pim.round(4).sort_values(ascending=False).to_dict()
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.barh(pim.index.str.replace("_", " "), pim.values, color=[GCOL[GROUP[f]] for f in pim.index], height=.7)
for i, v in enumerate(pim.values):
    ax.text(max(v, 0) + .002, i, f"{v:.3f}", va="center", fontsize=8, color=INK)
ax.set_xlabel("Drop in F1 when the feature is shuffled"); ax.set_title("What drives the final model (permutation importance)")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GCOL.values()]
ax.legend(handles, GCOL.keys(), frameon=False, fontsize=7.5, loc="lower right"); style_grid(ax, "x")
fig.tight_layout(); save(fig, "it11_permutation_importance")

# ---------- sensitivity: without Response ----------
nr = [c for c in FEATS if c != "Response"]
sens_model = clone(fitted[final_name]);
sens_model.set_params(**{}) if False else None
# rebuild same architecture without Response
def rebuild(cols):
    ts = {n: clone(tuned[n]).set_params(prep=make_prep(cols)) for n in top3}
    if final_name == "Stacking meta-classifier":
        return StackingClassifier(estimators=list(ts.items()), final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"),
                                  cv=5, stack_method="predict_proba", n_jobs=-1)
    return ts[final_name.replace(" (tuned)", "")]
sm = rebuild(nr).fit(Xtr[nr], ytr)
R["sensitivity_no_response_test"] = {k: float(v) for k, v in test_metrics(sm, Xte[nr], yte).items()}

# ---------- final deployment model refit on all clean data ----------
final_full = rebuild(FEATS) if final_name == "Stacking meta-classifier" else clone(fitted[final_name])
final_full.fit(df[FEATS], y)
joblib.dump(final_full, "deploy/model.joblib")
allowed = {c: sorted(df[c].unique().tolist(), key=lambda v: ORDER.get(c, sorted(df[c].unique())).index(v) if v in ORDER.get(c, []) else 0) for c in FEATS if c != "Age"}
meta_json = {"features": FEATS, "allowed_values": allowed, "age_range": [15, 90], "model": final_name,
             "threshold": 0.5, "positive_label": "Recurrence", "trained_on_rows": int(len(df))}
json.dump(meta_json, open("deploy/model_meta.json", "w"), indent=2)
# also save the stacking meta-classifier trained on all clean data (optional alternative for deployment)
stack_full = StackingClassifier(estimators=[(n, clone(tuned[n])) for n in top3],
                                final_estimator=LogisticRegression(max_iter=2000, class_weight="balanced"),
                                cv=5, stack_method="predict_proba", n_jobs=-1).fit(df[FEATS], y)
joblib.dump(stack_full, "deploy/model_stack.joblib")

# ---------- 5. BUSINESS CHARTS ----------
n_tot = len(df); rate = y.mean()
# out-of-fold probabilities of the final architecture for risk tiers
oof_model = rebuild(FEATS) if final_name == "Stacking meta-classifier" else clone(fitted[final_name])
oof = cross_val_predict(oof_model, df[FEATS], y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba", n_jobs=1)[:, 1]
df["oof_p"] = oof
tiers = pd.cut(oof, [-.01, .2, .6, 1.01], labels=["Low (<20%)", "Medium (20-60%)", "High (>60%)"])
tier_tab = df.groupby(tiers, observed=False).y.agg(["count", "sum", "mean"]).rename(columns={"count": "patients", "sum": "recurred", "mean": "rate"})
R["risk_tiers"] = tier_tab.round(3).reset_index().rename(columns={"index": "tier"}).astype({"tier": str}).to_dict("records")
oof_pred = (oof >= .5).astype(int)
R["oof_metrics"] = dict(accuracy=float(accuracy_score(y, oof_pred)), precision=float(precision_score(y, oof_pred)),
                        recall=float(recall_score(y, oof_pred)), f1=float(f1_score(y, oof_pred)), roc_auc=float(roc_auc_score(y, oof)))
R["oof_cm"] = confusion_matrix(y, oof_pred).tolist()

# B1: KPI tiles
fig, axes = plt.subplots(1, 4, figsize=(12, 2.2))
kp = [("Patients analysed", f"{n_tot}", "after removing duplicates", PAL[0]),
      ("Cancer came back", f"{int(y.sum())}", f"{rate:.1%} of patients", PAL[1]),
      ("Flagged High risk (Risk field)", f"{int((df.Risk == 'High').sum())}", f"{(df.Risk == 'High').mean():.1%} of patients", PAL[7]),
      ("Median age", f"{df.Age.median():.0f}", f"range {df.Age.min()}-{df.Age.max()} years", PAL[2])]
for ax, (t, v, sub, c) in zip(axes, kp):
    ax.axis("off"); ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="#f9f9f9", ec="#e7e7e7"))
    ax.add_patch(plt.Rectangle((0, 0), .035, 1, transform=ax.transAxes, fc=c, ec="none"))
    ax.text(.1, .78, t, fontsize=10, color=INK2, transform=ax.transAxes)
    ax.text(.1, .38, v, fontsize=30, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.text(.1, .12, sub, fontsize=9, color=INK2, transform=ax.transAxes)
fig.tight_layout(); save(fig, "bz01_kpis")

def rate_bar(ax, col, title, order=None, colors=None):
    g = df.groupby(col).y.agg(["count", "sum", "mean"])
    g = g.reindex(order) if order else g.sort_values("mean")
    cols = colors or [PAL[i % 8] for i in range(len(g))]
    ax.bar(range(len(g)), g["mean"] * 100, color=cols, width=.68)
    for i, (m, c, s_) in enumerate(zip(g["mean"], g["count"], g["sum"])):
        ax.text(i, m * 100 + 2, f"{m:.0%}\n{int(s_)} of {int(c)}", ha="center", fontsize=8, color=INK)
    ax.axhline(rate * 100, color=INK2, ls="--", lw=1); ax.text(.99, .985, f"dashed line = overall average {rate:.0%}", ha="right", va="top", transform=ax.transAxes, fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(g))); ax.set_xticklabels([str(i).replace(" ", "\n", 1) if len(str(i)) > 10 else str(i) for i in g.index], fontsize=8)
    ax.set_ylim(0, 118); ax.set_ylabel("Recurrence rate (%)"); ax.set_title(title); style_grid(ax)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
rate_bar(axes[0], "Risk", "Recurrence rate by clinical risk level", ORDER["Risk"], [PAL[2], PAL[3], PAL[7]])
rate_bar(axes[1], "Response", "Recurrence rate by response to treatment", ORDER["Response"], [PAL[2], PAL[3], PAL[1], PAL[7]])
fig.tight_layout(); save(fig, "bz02_risk_response")

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
rate_bar(axes[0], "Stage", "By cancer stage", ORDER["Stage"], [PAL[2], PAL[3], PAL[1], PAL[4], PAL[7]])
rate_bar(axes[1], "Pathology", "By cancer type (pathology)")
rate_bar(axes[2], "Focality", "By tumour focality")
fig.tight_layout(); save(fig, "bz03_stage_pathology")

df["Age_band"] = pd.cut(df.Age, [14, 29, 44, 59, 90], labels=["15-29", "30-44", "45-59", "60+"])
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
rate_bar(axes[0], "Age_band", "By age band", ["15-29", "30-44", "45-59", "60+"], [PAL[0], PAL[2], PAL[3], PAL[1]])
rate_bar(axes[1], "Gender", "By gender", None, [PAL[6], PAL[4]])
rate_bar(axes[2], "Smoking", "By current smoking", None, [PAL[2], PAL[7]])
fig.tight_layout(); save(fig, "bz04_demographics")
R["rate_tables"] = {c: df.groupby(c, observed=True).y.agg(["count", "sum", "mean"]).round(3).reset_index().astype({c: str}).to_dict("records")
                    for c in ["Risk", "Response", "Stage", "Pathology", "Focality", "Age_band", "Gender", "Smoking"]}

# B5: patient mix (stacked) with numbers
fig, ax = plt.subplots(figsize=(9, 3.2))
mix = pd.crosstab(df.Risk, df[TARGET]).reindex(ORDER["Risk"])
left = np.zeros(3)
for c, col, lab in [("No", C_NO, "No recurrence"), ("Yes", C_YES, "Recurrence")]:
    v = mix[c].values; ax.barh(ORDER["Risk"], v, left=left, color=col, label=lab, edgecolor="white", linewidth=2)
    for i, (l, vv) in enumerate(zip(left, v)):
        if vv: ax.text(l + vv / 2, i, f"{vv}\n({vv / mix.iloc[i].sum():.0%})", ha="center", va="center", color="white", fontsize=9, fontweight="bold")
    left += v
ax.set_xlabel("Patients"); ax.set_title("Patient mix: how many patients sit in each risk group, and what happened to them")
ax.legend(frameon=False, loc="lower right"); ax.invert_yaxis(); style_grid(ax, "x")
fig.tight_layout(); save(fig, "bz05_patient_mix")

# B6: model in plain language (OOF)
cmo = np.array(R["oof_cm"]); tn, fp, fn, tp = cmo.ravel()
fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), gridspec_kw={"width_ratios": [1, 1.15]})
ax = axes[0]
vals = [tp, fn, tn, fp]
lbl = ["Recurrences\nCAUGHT", "Recurrences\nMISSED", "Safe patients\ncorrectly cleared", "False\nalarms"]
b = ax.bar(lbl, vals, color=[PAL[2], PAL[7], PAL[0], PAL[3]], width=.62)
for r_, v in zip(b, vals):
    ax.text(r_.get_x() + r_.get_width() / 2, v + 4, str(v), ha="center", fontweight="bold", color=INK)
ax.set_title(f"What the model does with {n_tot} patients"); ax.set_ylim(0, max(vals) * 1.15); ax.set_ylabel("Patients"); style_grid(ax)
ax.tick_params(axis="x", labelsize=8)
ax = axes[1]
tt = tier_tab.reset_index(); tt.columns = ["tier", "patients", "recurred", "rate"]
b = ax.bar(tt.tier.astype(str), tt.rate * 100, color=[PAL[2], PAL[3], PAL[7]], width=.6)
for r_, (_, row) in zip(b, tt.iterrows()):
    ax.text(r_.get_x() + r_.get_width() / 2, row.rate * 100 + 2, f"{row.rate:.0%}\n{int(row.recurred)} of {int(row.patients)}", ha="center", fontsize=9, color=INK)
ax.set_ylim(0, 118); ax.set_ylabel("Actual recurrence rate (%)"); ax.set_title("Model risk tiers match what really happened"); style_grid(ax)
ax.set_xlabel("Predicted recurrence probability (cross-validated)")
fig.tight_layout(); save(fig, "bz06_model_business")

json.dump(R, open("results.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("DONE", final_name, "features:", FEATS)
