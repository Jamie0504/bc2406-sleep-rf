# In[9]:


# ============================================
# Random Forest: Link poor sleep -> poor health
# ============================================
import re, math, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             roc_auc_score, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import PartialDependenceDisplay
import matplotlib.pyplot as plt


# In[11]:


# -------------------------------
# 1) Utilities
# -------------------------------
def parse_time_to_minutes_since_midnight(x):
    if pd.isna(x): return np.nan
    s = str(x).strip()
    fmts = ["%H:%M", "%I:%M %p", "%I:%M%p", "%H.%M", "%I %p", "%H:%M:%S"]
    for fmt in fmts:
        try:
            t = datetime.strptime(s, fmt)
            return t.hour*60 + t.minute
        except Exception:
            continue
    try:
        v = float(s)
        if 0 <= v < 24:
            return int(v*60)
    except Exception:
        pass
    return np.nan

def minutes_wrap_diff(bed_min, wake_min):
    if np.isnan(bed_min) or np.isnan(wake_min): return np.nan
    if wake_min >= bed_min: return wake_min - bed_min
    return (24*60 - bed_min) + wake_min

def map_scale(x: str):
    """Standardized 0–4 scale (Difficulty Falling Asleep / Wake Up Trouble / Device Use / Caffeine Use / Physical Activity, etc.)"""
    if x is None or (isinstance(x, float) and pd.isna(x)): return np.nan
    s = str(x).strip()
    if s == "Never": return 0
    if s == "Rarely (1-2 times a week)": return 1
    if s == "Sometimes (3-4 times a week)": return 2
    if s == "Often (5-6 times a week)": return 3
    if s in ("Every night","Every day"): return 4
    return np.nan

def map_missed_classes(x: str):
    if x is None or (isinstance(x, float) and pd.isna(x)): return np.nan
    s = str(x).strip()
    if s == "Never": return 0
    if s == "Rarely (1-2 times a month)": return 1
    if s == "Sometimes (1-2 times a week)": return 2
    if s == "Often (3-4 times a week)": return 3
    if s == "Always": return 4
    return np.nan

def map_sleep_hours(x: str):
    if x is None or (isinstance(x, float) and pd.isna(x)): return np.nan
    s = str(x).strip()
    if s == "Less than 4 hours": return 3.0
    if s == "4-5 hours":        return 5.0
    if s == "6-7 hours":        return 6.5
    if s == "7-8 hours":        return 7.5
    if s == "More than 8 hours":return 9.0
    return np.nan

def map_gender(x: str):
    if x == "Male": return 0
    if x == "Female": return 1
    if x == "Prefer not to say": return np.nan
    return np.nan

def map_year(x: str):
    s = str(x)
    if re.search(r"First", s, flags=re.I):  return 1
    if re.search(r"Second", s, flags=re.I): return 2
    if re.search(r"Third", s, flags=re.I):  return 3
    if re.search(r"Fourth", s, flags=re.I): return 4
    if re.search(r"Graduate", s, flags=re.I): return 5
    return np.nan

def map_stress(x: str):
    if x == "No stress": return 0
    if x == "Low stress": return 1
    if x == "Moderate stress": return 2
    if x == "High stress": return 3
    if x == "Extremely high stress": return 4
    return np.nan

def map_conc_or_fatigue(x: str):
    if x == "Never": return 0
    if x == "Rarely": return 1
    if x == "Sometimes": return 2
    if x == "Often": return 3
    if x == "Always": return 4
    return np.nan

def quality_to_10(x: str):
    """The SleepQuality text is mapped to 0–10 (consistent with the previous threshold)"""
    if not isinstance(x, str): return np.nan
    s = x.strip().lower()
    if "very good" in s: return 9
    if s == "good":      return 7
    if "average" in s:   return 5
    if s == "poor":      return 3
    if "very poor" in s: return 1
    return np.nan


# In[13]:


# -------------------------------
# 2) Canonical dataframes
# -------------------------------
def build_sleep_df(sleep_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize adult data into a unified column：
    sleep_duration, sleep_quality, stress, heart_rate, bmi_category, daily_steps,
    activity_level, sleep_disorder, map
    """
    df = pd.DataFrame(index=sleep_raw.index)
    if "Sleep Duration" in sleep_raw.columns:
        df["sleep_duration"] = pd.to_numeric(sleep_raw["Sleep Duration"], errors="coerce")
    if "Quality of Sleep" in sleep_raw.columns:
        df["sleep_quality"]  = pd.to_numeric(sleep_raw["Quality of Sleep"], errors="coerce")
    if "Stress Level" in sleep_raw.columns:
        df["stress"]         = pd.to_numeric(sleep_raw["Stress Level"], errors="coerce")
    if "Heart Rate" in sleep_raw.columns:
        df["heart_rate"]     = pd.to_numeric(sleep_raw["Heart Rate"], errors="coerce")
    if "BMI Category" in sleep_raw.columns:
        df["bmi_category"]   = sleep_raw["BMI Category"].astype(str)
    if "Daily Steps" in sleep_raw.columns:
        df["daily_steps"]    = pd.to_numeric(sleep_raw["Daily Steps"], errors="coerce")
    if "Physical Activity Level" in sleep_raw.columns:
        df["activity_level"] = pd.to_numeric(sleep_raw["Physical Activity Level"], errors="coerce")
    if "Sleep Disorder" in sleep_raw.columns:
        df["sleep_disorder"] = sleep_raw["Sleep Disorder"].astype(str)

    if "Blood Pressure" in sleep_raw.columns:
        bp = sleep_raw["Blood Pressure"].astype(str).str.extract(r"^\s*(\d+)\s*/\s*(\d+)\s*$")
        systolic  = pd.to_numeric(bp[0], errors="coerce")
        diastolic = pd.to_numeric(bp[1], errors="coerce")
        df["map"] = (systolic + 2 * diastolic) / 3.0

    return df

def build_student_df(student_raw: pd.DataFrame) -> pd.DataFrame:
    """
    The column names should be consistent with the group's unified version：
    Timestamp, YearOfStudy, Gender, DifficultyFallingAsleep, SleepHours, WakeUpTrouble,
    SleepQuality, ConcentrationDifficulty, DaytimeFatigue, MissedClasses, AssignmentImpact,
    DeviceUsage, CaffeineUse, PhysicalActivity, StressLevel, AcademicPerformance
    """
    df0 = student_raw.copy()

    expected_cols = [
        "Timestamp","YearOfStudy","Gender","DifficultyFallingAsleep","SleepHours",
        "WakeUpTrouble","SleepQuality","ConcentrationDifficulty","DaytimeFatigue",
        "MissedClasses","AssignmentImpact","DeviceUsage","CaffeineUse","PhysicalActivity",
        "StressLevel","AcademicPerformance"
    ]
    
    if not set(expected_cols).issubset(set(df0.columns)) and len(df0.columns) == 16:
        df0.columns = expected_cols

    df = pd.DataFrame(index=df0.index)

    to10 = lambda v: (np.nan if pd.isna(v) else float(v)*2.5)

    df["sleep_duration"] = df0["SleepHours"].apply(map_sleep_hours)
    df["sleep_quality"]  = df0["SleepQuality"].apply(quality_to_10)

    df["insomnia"]       = df0["DifficultyFallingAsleep"].apply(map_scale).apply(to10)
    df["stress"]         = df0["StressLevel"].apply(map_stress).apply(to10)
    df["fatigue"]        = df0["DaytimeFatigue"].apply(map_conc_or_fatigue).apply(to10)

    conc_0_4             = df0["ConcentrationDifficulty"].apply(map_conc_or_fatigue)
    df["concentration"]  = conc_0_4.apply(lambda v: np.nan if pd.isna(v) else (4 - v) * 2.5)

    df["screen_time"]    = df0["DeviceUsage"].apply(map_scale).apply(to10)
    df["caffeine"]       = df0["CaffeineUse"].apply(map_scale).apply(to10)
    df["activity_level"] = df0["PhysicalActivity"].apply(map_scale).apply(to10)

    df["gender"]         = df0["Gender"].apply(map_gender)
    df["year_of_study"]  = df0["YearOfStudy"].apply(map_year)

    return df


# In[15]:


# -------------------------------
# 3) Labels
# -------------------------------
def derive_sleep_features(df):
    if "bedtime" in df.columns:
        df["bedtime_min"] = df["bedtime"].apply(parse_time_to_minutes_since_midnight)
    if "wakeup" in df.columns:
        df["wakeup_min"] = df["wakeup"].apply(parse_time_to_minutes_since_midnight)
    if "sleep_duration" not in df.columns:
        if "bedtime_min" in df.columns and "wakeup_min" in df.columns:
            est_minutes = df.apply(lambda r: minutes_wrap_diff(
                r.get("bedtime_min", np.nan), r.get("wakeup_min", np.nan)), axis=1)
            df["sleep_duration"] = est_minutes / 60.0
    if "sleep_duration" in df.columns:
        df["sleep_duration"] = pd.to_numeric(df["sleep_duration"], errors="coerce")
        df.loc[(df["sleep_duration"] <= 0) | (df["sleep_duration"] > 16), "sleep_duration"] = np.nan
    return df

def make_poor_sleep(df):
    conds = []
    if "sleep_duration" in df.columns:
        conds.append(pd.to_numeric(df["sleep_duration"], errors="coerce") < 7)
    if "sleep_quality" in df.columns:
        conds.append(pd.to_numeric(df["sleep_quality"], errors="coerce") <= 6)
    if "insomnia" in df.columns:
        conds.append(pd.to_numeric(df["insomnia"], errors="coerce") >= 7)
    if "sleep_disorder" in df.columns:
        sd = df["sleep_disorder"].astype(str)
        conds.append(sd.str.contains(r"\b(sleep|insomnia)\b", case=False, na=False))

    if len(conds) == 0:
        df["poor_sleep"] = np.nan
    else:
        any_bad = conds[0]
        for k in conds[1:]:
            any_bad = any_bad | k
        df["poor_sleep"] = any_bad.astype(int)
    return df


def make_poor_health(df):
    flags = pd.DataFrame(index=df.index)
    if "stress" in df.columns:
        flags["stress_bad"] = pd.to_numeric(df["stress"], errors="coerce") >= 7
    if "fatigue" in df.columns:
        flags["fatigue_bad"] = pd.to_numeric(df["fatigue"], errors="coerce") >= 7
    if "concentration" in df.columns:
        flags["conc_bad"] = pd.to_numeric(df["concentration"], errors="coerce") <= 3
    if "bmi_category" in df.columns:
        flags["bmi_bad"] = df["bmi_category"].astype(str).str.contains("overweight|obese", case=False, na=False)
    if "heart_rate" in df.columns:
        flags["hr_bad"] = pd.to_numeric(df["heart_rate"], errors="coerce") >= 90
    if "sleep_disorder" in df.columns:
        flags["sd_bad"] = df["sleep_disorder"].astype(str).str.contains(r"\b(sleep|insomnia)\b", case=False, na=False)

    bad_count = flags.sum(axis=1, skipna=True)
    df["poor_health"] = (bad_count >= 2).astype(int)
    return df


# In[17]:


# -------------------------------
# 4) Modeling per dataset
# -------------------------------
def run_random_forest_per_dataset(df_harmonized, dataset_name="dataset"):
    print(f"\n================= {dataset_name}: Data prep =================")
    df = df_harmonized.copy()

    df = derive_sleep_features(df)
    df = make_poor_sleep(df)
    df = make_poor_health(df)

    df = df[~df["poor_health"].isna()].copy()
    df["poor_health"] = df["poor_health"].astype(int)

    leakage_vars = set([
        c for c in ["stress","heart_rate","bmi_category","fatigue","concentration","sleep_disorder"]
        if c in df.columns
    ])

    candidates = [
        "poor_sleep",
        "sleep_duration","sleep_quality","insomnia",
        "caffeine","screen_time","sleep_consistency",
        "daily_steps","activity_level","calories",
        "bedtime","wakeup","bedtime_min","wakeup_min",
        "map"
    ]
    X_cols = [c for c in candidates if c in df.columns and c not in leakage_vars]

    numeric_like = ["poor_sleep","sleep_duration","sleep_quality","insomnia",
                    "caffeine","screen_time","sleep_consistency",
                    "daily_steps","activity_level","calories","bedtime_min","wakeup_min",
                    "map"]
    for c in X_cols:
        if c in numeric_like:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    valid = df[X_cols].notna().sum(axis=1) > 0
    df = df[valid].copy()

    print(f"Rows after target & feature filtering: {len(df)}")
    print(f"Features used: {X_cols}")

    X = df[X_cols].copy()
    y = df["poor_health"].copy()

    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    pre = ColumnTransformer(
        transformers=[
            ("num","passthrough",num_cols),
            ("cat",OneHotEncoder(handle_unknown="ignore",sparse_output=False),cat_cols)
        ],
        remainder="drop"
    )

    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        max_features="sqrt",
        min_samples_leaf=1
    )

    pipe = Pipeline([("prep",pre),("rf",rf)])

    vals_unique = np.unique(y)
    print("\n=== Label distribution check ===")
    if len(vals_unique) >= 1:
        try:
            print("Overall :", np.bincount(y))
        except Exception:
            print("Overall (classes->counts):", {int(k): int((y==k).sum()) for k in vals_unique})
    if len(vals_unique) < 2:
        print("⚠️  Target only has 1 class after labeling; ROC/AUC will be NaN.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y if len(vals_unique)>=2 else None, random_state=42
    )
    try:
        print("Train   :", np.bincount(y_train))
        print("Test    :", np.bincount(y_test))
    except Exception:
        pass

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    proba = pipe.predict_proba(X_test) if hasattr(pipe.named_steps["rf"], "predict_proba") else None
    if isinstance(proba, np.ndarray) and proba.ndim==2 and proba.shape[1] >= 2:
        y_prob = proba[:,1]
    else:
        y_prob = None

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, zero_division=0)
    roc = roc_auc_score(y_test, y_prob) if (y_prob is not None and len(np.unique(y_test))==2) else np.nan

    print("\n=== Hold-out Test Metrics ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {roc:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=4))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) if len(vals_unique)>=2 else None
    if cv is not None:
        cv_acc = cross_val_score(pipe, X, y, scoring="accuracy", cv=cv, n_jobs=-1)
        cv_f1  = cross_val_score(pipe, X, y, scoring="f1",       cv=cv, n_jobs=-1)
        try:
            cv_roc = cross_val_score(pipe, X, y, scoring="roc_auc", cv=cv, n_jobs=-1)
        except Exception:
            cv_roc = np.array([np.nan]*5)
        print("\n=== 5-Fold CV (mean ± std) ===")
        print(f"Accuracy : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")
        print(f"F1-score : {cv_f1 .mean():.4f} ± {cv_f1 .std():{'.4f'}}")
        print(f"ROC-AUC  : {np.nanmean(cv_roc):.4f} ± {np.nanstd(cv_roc):.4f}")
    else:
        cv_acc = cv_f1 = np.array([np.nan])
        cv_roc = np.array([np.nan])
        print("\n=== 5-Fold CV ===\nSkipped because target has only one class.")

    cm = confusion_matrix(y_test, y_pred)
    fig = plt.figure(figsize=(4,4))
    plt.imshow(cm, interpolation='nearest')
    plt.title(f"{dataset_name} - Confusion Matrix")
    plt.xticks(range(cm.shape[1]), [f"Pred {i}" for i in range(cm.shape[1])])
    plt.yticks(range(cm.shape[0]), [f"True {i}" for i in range(cm.shape[0])])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout(); plt.show()

    feat_names = []
    feat_names.extend(num_cols)
    if len(cat_cols)>0:
        ohe = pipe.named_steps["prep"].named_transformers_["cat"]
        feat_names.extend(list(ohe.get_feature_names_out(cat_cols)))
    importances = pipe.named_steps["rf"].feature_importances_
    fi = pd.DataFrame({"feature": feat_names, "importance": importances}).sort_values("importance", ascending=False)

    print("\nTop 20 Feature Importances:")
    print(fi.head(20))

    top_n = min(15, len(fi))
    fig = plt.figure(figsize=(7,6))
    plt.barh(fi["feature"].head(top_n)[::-1], fi["importance"].head(top_n)[::-1])
    plt.title(f"{dataset_name} - Top Feature Importances (RF)")
    plt.xlabel("Importance"); plt.tight_layout(); plt.show()

    for target_feat in ["poor_sleep", "sleep_duration"]:
        if target_feat in X.columns:
            try:
                fig, ax = plt.subplots(figsize=(5,4))
                PartialDependenceDisplay.from_estimator(
                    pipe, X, [target_feat], ax=ax, kind="average"
                )
                plt.title(f"{dataset_name} - PDP: {target_feat} -> P(poor_health=1)")
                plt.tight_layout(); plt.show()
            except Exception as e:
                print(f"PDP failed for {target_feat}: {e}")

    summary = {
        "dataset": dataset_name,
        "n_rows": len(df),
        "features_used": X_cols,
        "holdout": {"accuracy": acc, "f1": f1, "roc_auc": float(roc) if not (isinstance(roc, float) and math.isnan(roc)) else np.nan},
        "cv": {
            "acc_mean": float(np.nanmean(cv_acc)),
            "f1_mean":  float(np.nanmean(cv_f1)),
            "roc_mean": float(np.nanmean(cv_roc)),
        },
        "fi_head": fi.head(10)
    }
    return summary


# In[19]:


# -------------------------------
# 5) Load CSVs
# -------------------------------
sleep_raw   = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
student_raw = pd.read_csv("Student Insomnia and Educational Outcomes Dataset.csv")

df_sleep   = build_sleep_df(sleep_raw)
df_student = build_student_df(student_raw)

_tmp_a = make_poor_health(make_poor_sleep(derive_sleep_features(df_sleep.copy())))
_tmp_b = make_poor_health(make_poor_sleep(derive_sleep_features(df_student.copy())))
print("\n[Pre-check] Sleep dataset labels:",
      "poor_sleep", _tmp_a["poor_sleep"].value_counts(dropna=True).to_dict(),
      "poor_health", _tmp_a["poor_health"].value_counts(dropna=True).to_dict())
print("[Pre-check] Student dataset labels:",
      "poor_sleep", _tmp_b["poor_sleep"].value_counts(dropna=True).to_dict(),
      "poor_health", _tmp_b["poor_health"].value_counts(dropna=True).to_dict())


# In[21]:


# -------------------------------
# 6) Run models
# -------------------------------
res_sleep   = run_random_forest_per_dataset(df_sleep,   dataset_name="Sleep Health & Lifestyle")
res_student = run_random_forest_per_dataset(df_student, dataset_name="Student Insomnia & Education")

print("\n================= Summary Across Datasets =================")
for res in [res_sleep, res_student]:
    print(f"\n[{res['dataset']}] rows={res['n_rows']}")
    print("Holdout ->", res["holdout"])
    print("CV mean  ->", res["cv"])
    print("Top features:\n", res["fi_head"])

