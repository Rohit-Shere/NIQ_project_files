#!/usr/bin/env python
# coding: utf-8

# In[2]:


import warnings, os
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                         # headless backend
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection   import train_test_split, cross_val_score
from sklearn.preprocessing     import LabelEncoder, StandardScaler
from sklearn.linear_model      import LogisticRegression, Ridge
from sklearn.ensemble          import (RandomForestClassifier,
                                       GradientBoostingClassifier,
                                       RandomForestRegressor,
                                       GradientBoostingRegressor)
from sklearn.metrics           import (accuracy_score, precision_score,
                                       recall_score, f1_score,
                                       roc_auc_score, classification_report,
                                       confusion_matrix,
                                       mean_absolute_error,
                                       mean_squared_error, r2_score,
                                       ConfusionMatrixDisplay)


# In[3]:


PALETTE   = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3",
             "#937860", "#DA8BC3", "#8C8C8C"]
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"figure.dpi": 130, "axes.titlesize": 13,
                     "axes.labelsize": 11, "figure.facecolor": "white"})


# In[5]:


print("\n" + "="*70)
print(" STEP 1 — LOAD & UNDERSTAND THE DATA")
print("="*70)

df_raw = pd.read_csv("Media_analytics.csv")

print(f"\nShape: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")
print("\nColumn overview:")
meta = {
    "event_id"              : "Unique event identifier (dropped in modelling)",
    "user_id"               : "Customer identifier (used for aggregation)",
    "age_group"             : "Customer age bracket (ordinal categorical)",
    "gender"                : "Customer gender (nominal categorical)",
    "device_type"           : "Device used to watch content (nominal)",
    "os"                    : "Operating system of the device (nominal)",
    "content_type"          : "Type of content viewed (Movie / Series / News / etc.)",
    "content_genre"         : "Genre of the content (nominal)",
    "watch_duration_minutes": "Minutes watched in a session (numeric — engagement proxy)",
    "session_start_hour"    : "Hour of day the session began (0-23)",
    "ad_exposure_count"     : "Number of ads shown (regression TARGET)",
    "ad_skipped"            : "1 if user skipped ads, 0 otherwise (binary)",
    "subscription_type"     : "Free / Ad-supported / Premium (ordered categorical)",
    "network_type"          : "Network used: WiFi / 4G / 3G (nominal)",
    "buffering_events"      : "Count of buffering interruptions (quality metric)",
    "rating_given"          : "User rating 1-5; NaN if not rated",
    "timestamp"             : "Date-time of the session",
}
for col, desc in meta.items():
    print(f"  {col:<30s} → {desc}")

print("\nMissing values:\n", df_raw.isnull().sum()[df_raw.isnull().sum() > 0])
print("\nTarget distributions:")
print("  subscription_type:\n", df_raw.subscription_type.value_counts())
print("\n  ad_exposure_count (stats):\n",
      df_raw.ad_exposure_count.describe().to_string())



# In[6]:


print("\n" + "="*70)
print(" STEP 2 — DATA PREPROCESSING")
print("="*70)

df = df_raw.copy()

# ── 2a. Parse timestamp ──────────────────────────────────────────────────────
df["timestamp"] = pd.to_datetime(df["timestamp"], dayfirst=True, errors="coerce")
df["hour"]      = df["timestamp"].dt.hour          # redundant with session_start_hour but kept
df["dayofweek"] = df["timestamp"].dt.dayofweek     # 0=Mon … 6=Sun
df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)

# ── 2b. Handle missing values ────────────────────────────────────────────────
df["rating_given"].fillna(df["rating_given"].median(), inplace=True)   # 947 NaNs
print(f"\nrating_given NaNs filled with median = {df_raw.rating_given.median()}")

# ── 2c. Target for classification: 'retained' ────────────────────────────────
# Business definition: Premium or Ad-supported users are "retained" (paying/engaged).
# Free users who skip ads are at highest churn risk.
df["retained"] = (df["subscription_type"] != "Free").astype(int)
print(f"\nRetention target distribution:\n{df['retained'].value_counts()}")
print(f"  Retained rate = {df['retained'].mean():.1%}")

# ── 2d. Encode categoricals ───────────────────────────────────────────────────
# Ordinal mapping for age_group & subscription_type
age_order = {"Under 18": 0, "18-24": 1, "25-34": 2, "35-44": 3,
             "45-54": 4, "55+": 5}
sub_order  = {"Free": 0, "Ad-supported": 1, "Premium": 2}

df["age_group_enc"]        = df["age_group"].map(age_order)
df["subscription_type_enc"]= df["subscription_type"].map(sub_order)

# Nominal — Label encode remaining categoricals
nominal_cols = ["gender", "device_type", "os",
                "content_type", "content_genre", "network_type"]
le_dict = {}
for col in nominal_cols:
    le = LabelEncoder()
    df[col + "_enc"] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le

print("\nCategorical encoding complete.")
print(f"  Ordinal : age_group, subscription_type")
print(f"  Nominal : {nominal_cols}")


# In[7]:


print("\n" + "="*70)
print(" STEP 3 — FEATURE ENGINEERING")
print("="*70)

# Engagement score: combines watch time and rating
df["engagement_score"] = (
    df["watch_duration_minutes"] * df["rating_given"] /
    (df["buffering_events"] + 1)           # penalise buffering
)

# Session time-of-day bucket (Morning/Afternoon/Evening/Night)
def tod(h):
    if  5 <= h < 12: return 0   # Morning
    if 12 <= h < 17: return 1   # Afternoon
    if 17 <= h < 22: return 2   # Evening
    return 3                     # Night
df["time_of_day"] = df["session_start_hour"].apply(tod)

# Ad efficiency: ratio of ads watched vs shown
df["ad_completion_rate"] = 1 - df["ad_skipped"]   # 1 = completed, 0 = skipped

# Binge flag: session longer than 60th-percentile watch time
p60 = df["watch_duration_minutes"].quantile(0.6)
df["binge_flag"] = (df["watch_duration_minutes"] >= p60).astype(int)

print(f"\nNew features created:")
print(f"  engagement_score     — watch_duration × rating / (buffering+1)")
print(f"  time_of_day          — 0=Morning, 1=Afternoon, 2=Evening, 3=Night")
print(f"  ad_completion_rate   — 1 if ad watched fully, 0 if skipped")
print(f"  binge_flag           — 1 if session ≥ {p60:.1f} min (60th pctile)")
print(f"  is_weekend           — 1 if Saturday or Sunday")



# In[8]:


print("\n" + "="*70)
print(" STEP 4 — EXPLORATORY DATA ANALYSIS")
print("="*70)

# ── Figure 1: Customer Overview ───────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle("Figure 1 — Customer Profile Overview", fontsize=15, fontweight="bold")

# 1-a Subscription distribution
ax = axes[0, 0]
vc = df["subscription_type"].value_counts()
bars = ax.bar(vc.index, vc.values, color=PALETTE[:3], edgecolor="white", linewidth=1.2)
ax.bar_label(bars, labels=[f"{v:,}" for v in vc.values], padding=4, fontsize=10)
ax.set_title("Subscription Type Distribution")
ax.set_ylabel("Users")

# 1-b Age group breakdown by retention
ax = axes[0, 1]
ct = df.groupby(["age_group", "retained"]).size().unstack().fillna(0)
age_order_list = ["Under 18","18-24","25-34","35-44","45-54","55+"]
ct = ct.reindex([a for a in age_order_list if a in ct.index])
ct.plot(kind="bar", ax=ax, color=[PALETTE[0], PALETTE[1]], edgecolor="white",
        linewidth=0.8, legend=True)
ax.set_title("Retention by Age Group")
ax.set_ylabel("Count")
ax.set_xlabel("")
ax.legend(["Not Retained", "Retained"], fontsize=9)
ax.tick_params(axis="x", rotation=30)

# 1-c Watch duration by subscription
ax = axes[0, 2]
order_sub = ["Free", "Ad-supported", "Premium"]
df.boxplot(column="watch_duration_minutes", by="subscription_type",
           ax=ax, grid=False,
           boxprops=dict(color=PALETTE[0]),
           medianprops=dict(color=PALETTE[3], linewidth=2))
ax.set_title("Watch Duration by Subscription")
ax.set_xlabel("")
ax.set_ylabel("Minutes")
plt.sca(ax); plt.title("Watch Duration by Subscription"); plt.suptitle("")

# 1-d Buffering events by retention
ax = axes[1, 0]
df.groupby("retained")["buffering_events"].mean().plot(
    kind="bar", ax=ax, color=PALETTE[:2], edgecolor="white")
ax.set_title("Avg Buffering Events: Retained vs Churned")
ax.set_ylabel("Avg Buffering Events")
ax.set_xticklabels(["Not Retained", "Retained"], rotation=0)

# 1-e Device type usage
ax = axes[1, 1]
dev = df["device_type"].value_counts()
wedges, texts, auts = ax.pie(dev.values, labels=dev.index, autopct="%1.1f%%",
                              colors=PALETTE[:len(dev)],
                              startangle=140, pctdistance=0.8)
ax.set_title("Device Type Distribution")

# 1-f Rating distribution
ax = axes[1, 2]
df["rating_given"].hist(ax=ax, bins=10, color=PALETTE[2], edgecolor="white")
ax.set_title("Rating Distribution")
ax.set_xlabel("Rating")
ax.set_ylabel("Frequency")

savefig("fig1_customer_overview")
print("  → Figure 1 saved: Customer Overview")

# ── Figure 2: Ad Exposure Analysis ────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle("Figure 2 — Ad Exposure Analysis", fontsize=15, fontweight="bold")

# 2-a Ad exposure count distribution
ax = axes[0, 0]
df["ad_exposure_count"].hist(ax=ax, bins=20, color=PALETTE[4], edgecolor="white")
ax.set_title("Ad Exposure Count Distribution")
ax.set_xlabel("Ad Exposure Count")
ax.set_ylabel("Frequency")

# 2-b Avg ad exposure by subscription
ax = axes[0, 1]
ae_sub = df.groupby("subscription_type")["ad_exposure_count"].mean().reindex(order_sub)
bars = ax.bar(ae_sub.index, ae_sub.values, color=PALETTE[:3], edgecolor="white")
ax.bar_label(bars, labels=[f"{v:.2f}" for v in ae_sub.values], padding=3, fontsize=10)
ax.set_title("Avg Ad Exposure by Subscription Type")
ax.set_ylabel("Avg Ads Shown")

# 2-c Ad skip rate by device
ax = axes[0, 2]
skip = df.groupby("device_type")["ad_skipped"].mean().sort_values(ascending=False)
bars = ax.bar(skip.index, skip.values * 100, color=PALETTE[3], edgecolor="white")
ax.bar_label(bars, labels=[f"{v:.1f}%" for v in skip.values * 100], padding=3, fontsize=9)
ax.set_title("Ad Skip Rate by Device")
ax.set_ylabel("Skip Rate (%)")

# 2-d Ad exposure vs watch duration (scatter)
ax = axes[1, 0]
sample = df.sample(2000, random_state=42)
scatter = ax.scatter(sample["watch_duration_minutes"], sample["ad_exposure_count"],
                     c=sample["subscription_type_enc"], cmap="viridis",
                     alpha=0.4, s=15)
ax.set_title("Ad Exposure vs Watch Duration")
ax.set_xlabel("Watch Duration (min)")
ax.set_ylabel("Ad Exposure Count")
plt.colorbar(scatter, ax=ax, label="Sub Type (0=Free…2=Premium)")

# 2-e Hourly ad exposure pattern
ax = axes[1, 1]
hourly = df.groupby("session_start_hour")["ad_exposure_count"].mean()
ax.plot(hourly.index, hourly.values, marker="o", color=PALETTE[0], linewidth=2)
ax.fill_between(hourly.index, hourly.values, alpha=0.15, color=PALETTE[0])
ax.set_title("Avg Ad Exposure by Hour of Day")
ax.set_xlabel("Hour (0-23)")
ax.set_ylabel("Avg Ads")

# 2-f Ad exposure correlation heatmap
ax = axes[1, 2]
corr_cols = ["ad_exposure_count", "watch_duration_minutes",
             "buffering_events", "rating_given", "ad_skipped",
             "engagement_score", "subscription_type_enc"]
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, ax=ax, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", linewidths=0.5, center=0,
            annot_kws={"size": 8})
ax.set_title("Correlation Heatmap (Ad Exposure)")

savefig("fig2_ad_exposure_analysis")
print("  → Figure 2 saved: Ad Exposure Analysis")

# ── Figure 3: Retention Deep-Dive ─────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(17, 10))
fig.suptitle("Figure 3 — Retention Deep-Dive", fontsize=15, fontweight="bold")

# 3-a Retention rate by gender
ax = axes[0, 0]
ret_gen = df.groupby("gender")["retained"].mean() * 100
bars = ax.bar(ret_gen.index, ret_gen.values, color=PALETTE[:2], edgecolor="white")
ax.bar_label(bars, labels=[f"{v:.1f}%" for v in ret_gen.values], padding=3)
ax.set_title("Retention Rate by Gender")
ax.set_ylabel("Retention Rate (%)")
ax.set_ylim(0, 100)

# 3-b Engagement score: retained vs churned
ax = axes[0, 1]
df.boxplot(column="engagement_score", by="retained", ax=ax,
           boxprops=dict(color=PALETTE[0]),
           medianprops=dict(color=PALETTE[3], linewidth=2),
           grid=False)
ax.set_title("Engagement Score by Retention")
ax.set_xlabel("")
ax.set_ylabel("Engagement Score")
ax.set_xticklabels(["Not Retained", "Retained"])
plt.sca(ax); plt.title("Engagement Score by Retention"); plt.suptitle("")

# 3-c Network type vs retention
ax = axes[0, 2]
net_ret = df.groupby("network_type")["retained"].mean().sort_values(ascending=False) * 100
bars = ax.bar(net_ret.index, net_ret.values, color=PALETTE[2], edgecolor="white")
ax.bar_label(bars, labels=[f"{v:.1f}%" for v in net_ret.values], padding=3)
ax.set_title("Retention Rate by Network Type")
ax.set_ylabel("Retention Rate (%)")
ax.set_ylim(0, 100)

# 3-d Weekend vs weekday retention
ax = axes[1, 0]
wk_ret = df.groupby("is_weekend")["retained"].mean() * 100
ax.bar(["Weekday", "Weekend"], wk_ret.values, color=[PALETTE[0], PALETTE[1]],
       edgecolor="white")
for i, v in enumerate(wk_ret.values):
    ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=11)
ax.set_title("Retention Rate: Weekday vs Weekend")
ax.set_ylabel("Retention Rate (%)")
ax.set_ylim(0, 100)

# 3-e Content genre vs retention
ax = axes[1, 1]
genre_ret = (df.groupby("content_genre")["retained"].mean() * 100).sort_values(ascending=True)
ax.barh(genre_ret.index, genre_ret.values, color=PALETTE[2], edgecolor="white")
ax.set_title("Retention Rate by Content Genre")
ax.set_xlabel("Retention Rate (%)")

# 3-f Binge-watching flag vs retention
ax = axes[1, 2]
binge_ret = df.groupby("binge_flag")["retained"].mean() * 100
ax.bar(["Non-Binge", "Binge"], binge_ret.values, color=[PALETTE[3], PALETTE[2]],
       edgecolor="white")
for i, v in enumerate(binge_ret.values):
    ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=11)
ax.set_title("Retention Rate: Binge vs Non-Binge")
ax.set_ylabel("Retention Rate (%)")
ax.set_ylim(0, 100)

savefig("fig3_retention_deep_dive")
print("  → Figure 3 saved: Retention Deep-Dive")


# In[9]:


print("\n" + "="*70)
print(" STEP 5 — PREPARE FEATURE MATRICES")
print("="*70)

feature_cols = [
    "age_group_enc", "gender_enc", "device_type_enc", "os_enc",
    "content_type_enc", "content_genre_enc", "watch_duration_minutes",
    "session_start_hour", "ad_skipped", "network_type_enc",
    "buffering_events", "rating_given",
    "engagement_score", "time_of_day", "ad_completion_rate",
    "binge_flag", "is_weekend"
]

# Classification features (exclude subscription_type_enc → it IS the target basis)
clf_features = feature_cols.copy()
# Regression features (include subscription_type_enc; exclude ad_exposure_count)
reg_features  = feature_cols + ["subscription_type_enc"]

# Fill any remaining NaNs (e.g. from feature engineering on age_group_enc)
df[clf_features + ["subscription_type_enc"]] = \
    df[clf_features + ["subscription_type_enc"]].fillna(df[clf_features + ["subscription_type_enc"]].median())

X_clf = df[clf_features]
y_clf = df["retained"]

# Exclude ad_exposure_count from regression features (it's the target)
X_reg = df[reg_features]
y_reg = df["ad_exposure_count"]

# Train / test split (80 / 20)
X_clf_tr, X_clf_te, y_clf_tr, y_clf_te = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
X_reg_tr, X_reg_te, y_reg_tr, y_reg_te = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42)

# Scale for Logistic Regression / Ridge
scaler_clf = StandardScaler()
X_clf_tr_sc = scaler_clf.fit_transform(X_clf_tr)
X_clf_te_sc = scaler_clf.transform(X_clf_te)

scaler_reg = StandardScaler()
X_reg_tr_sc = scaler_reg.fit_transform(X_reg_tr)
X_reg_te_sc = scaler_reg.transform(X_reg_te)

print(f"  Classification features : {len(clf_features)}")
print(f"  Regression features     : {len(reg_features)}")
print(f"  Train size : {len(X_clf_tr):,}  |  Test size : {len(X_clf_te):,}")



# In[4]:


print("\n" + "="*70)
print(" STEP 6 — CLASSIFICATION: CUSTOMER RETENTION")
print("="*70)

clf_models = {
    "Logistic Regression" : (LogisticRegression(max_iter=1000, random_state=42),
                              X_clf_tr_sc, X_clf_te_sc),
    "Random Forest"       : (RandomForestClassifier(n_estimators=200, max_depth=10,
                                                     random_state=42, n_jobs=-1),
                              X_clf_tr,    X_clf_te),
    "Gradient Boosting"   : (GradientBoostingClassifier(n_estimators=200,
                                                         learning_rate=0.1,
                                                         max_depth=5,
                                                         random_state=42),
                              X_clf_tr,    X_clf_te),
}

clf_results = {}
for name, (model, X_tr, X_te) in clf_models.items():
    print(f"\n  Training {name} …")
    model.fit(X_tr, y_clf_tr)
    y_pred  = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    results = {
        "Accuracy" : accuracy_score(y_clf_te, y_pred),
        "Precision": precision_score(y_clf_te, y_pred),
        "Recall"   : recall_score(y_clf_te, y_pred),
        "F1"       : f1_score(y_clf_te, y_pred),
        "ROC-AUC"  : roc_auc_score(y_clf_te, y_proba),
        "model"    : model,
        "X_te"     : X_te,
        "y_pred"   : y_pred,
    }
    clf_results[name] = results
    print(f"    Accuracy={results['Accuracy']:.4f}  "
          f"F1={results['F1']:.4f}  "
          f"ROC-AUC={results['ROC-AUC']:.4f}")

# Classification metrics table
clf_df = pd.DataFrame({k: {m: v for m, v in v.items() if m not in ("model","X_te","y_pred")}
                       for k, v in clf_results.items()}).T
print("\n  ─── Classification Results Summary ───")
print(clf_df.to_string())



# In[2]:


print("\n" + "="*70)
print(" STEP 7 — REGRESSION: AD EXPOSURE COUNT")
print("="*70)

reg_models = {
    "Ridge Regression"    : (Ridge(alpha=1.0),
                              X_reg_tr_sc, X_reg_te_sc),
    "Random Forest Reg."  : (RandomForestRegressor(n_estimators=200, max_depth=10,
                                                    random_state=42, n_jobs=-1),
                              X_reg_tr,    X_reg_te),
    "Gradient Boosting Reg.": (GradientBoostingRegressor(n_estimators=200,
                                                          learning_rate=0.1,
                                                          max_depth=5,
                                                          random_state=42),
                               X_reg_tr,   X_reg_te),
}

reg_results = {}
for name, (model, X_tr, X_te) in reg_models.items():
    print(f"\n  Training {name} …")
    model.fit(X_tr, y_reg_tr)
    y_pred = model.predict(X_te)

    mae  = mean_absolute_error(y_reg_te, y_pred)
    rmse = np.sqrt(mean_squared_error(y_reg_te, y_pred))
    r2   = r2_score(y_reg_te, y_pred)

    reg_results[name] = {"MAE": mae, "RMSE": rmse, "R²": r2,
                          "model": model, "y_pred": y_pred}
    print(f"    MAE={mae:.4f}  RMSE={rmse:.4f}  R²={r2:.4f}")

reg_df = pd.DataFrame({k: {m: v for m, v in v.items() if m not in ("model","y_pred")}
                       for k, v in reg_results.items()}).T
print("\n  ─── Regression Results Summary ───")
print(reg_df.to_string())


# In[ ]:




