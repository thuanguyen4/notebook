#!/usr/bin/env python
# coding: utf-8

# # **CARD FRAUD DETECTION**

# ## **1. Introduction**

# #### 1.1 The most common metrics for imbalanced data

# The most common metrics to use for imbalanced datasets are:
# - F1 score
# - Precision
# - Recall
# - AUC score (AUC ROC)
# - Precision-Recall AUC (PR AUC)
# - G-Mean
# 
# It is good practice to track multiple metrics when developing a machine learning model as each highlihts different aspects of model performance.

# #### 1.2 Choosing metrics

# - Are you predicting probabilities?
#   - Is the positive class more important?
#     - Use **Precision-Recall AUC (PR AUC)**
#   - Are both classes equally important?
#     - Use ROC AUC
#   - Do you need probabilities?
#     - Use **Brier Score and Brier Skill Score**
# - Are you predicting class lables?
#   - Are False Negatives and False Positives equally important?
#     - Use F1 Score
#   - Are False Negatives more imporant?
#     - Use F2 Score
#   - Are False Positives more important?
#     - Use **F0.5 Score**
#   - Are both classes important?
#     - Do you have < 80-90% examples for the majority class?
#       - Use Accuracy
#     - Do you have > 80-90% examples for the majority class?
#       - Use **G-Mean**
# 
# From the above decision tree and the problem at hand - which we would like to have the probability score broken down for a more detailed analysis of the predictions post-model - it is suitable to use PR AUC as the main objective of the model, while also keeping tracks on the Brier Score as well as F0.5 and G-Mean

# ## **2. Set-up**

# In[1]:


import pandas as pd
import polars as pl
import xgboost as xgb

from src import Model
# from src_old import Model
from src.core import load_data, save_data
from src.pipeline import INPUT_SCHEMA as schema
from src.utils import compute_metrics, print_metrics, calibration_by_pct, calibration_by_score

from sklearn.metrics import precision_recall_curve, average_precision_score

# DATA_VERSION = schema['db_table']['DATA_VERSION']
DATA_VERSION = 'extra_150'
INDEX = schema['required_columns']['index']
TARGET = schema["required_columns"]["TARGET"]
time_index = schema['required_columns']['time_index']
amt_col = schema["required_columns"]["amt_col"]
metadata_keys = [INDEX, TARGET, amt_col, time_index]
cols_to_drop = sum([f for f in schema['cols_to_drop'].values() if f], [])
DAYS_DROP = 90 # and drop all 180D features, otherwise, drop up to 180 days

# Target column
# Original label: corrected_col = TARGET
# Corrected label: corrected_col = "fraud_corrected_label"
corrected_col = "fraud_corrected_label"


# In[2]:


model_type = 'catboost'
model_variant = 'baseline'
model_name = f"{model_type}_{model_variant}"


# ## **6. Baseline (no oversampling)**

# #### 6.1 Load data

# In[3]:


train = load_data(f"train_cb_{DATA_VERSION}", "model_input", lazy=True)
test = load_data(f"test_cb_{DATA_VERSION}", "model_input", lazy=True)
classes = load_data(f"data_classes_{DATA_VERSION}.pkl", 'intermediate')
features = load_data(f"features_{DATA_VERSION}.pkl", "model_input")


# - Drop zero-amount transactions

# In[4]:


train = train.filter(pl.col(amt_col).fill_null(0) != 0)
test = test.filter(pl.col(amt_col).fill_null(0) != 0)


# In[5]:


INDEX in test.columns


# In[6]:


FULL_FEATURES = [
    col
    for col in classes['num_cols']
    + classes['cat_cols']
    if col not in features['invalid']
]
feats_dropped = [
    col for col in FULL_FEATURES
    if col in sum(schema['cols_to_drop'].values(),schema['cols_excl'])
    # if '180D' in col
]


# In[7]:


len(feats_dropped)


# In[8]:


FEATURES = [
    feat
    for feat in FULL_FEATURES
    if feat in train.columns
    and feat not in feats_dropped
]
len(FEATURES)


# In[9]:


# x_train, y_train = train.select(FEATURES), train.select(TARGET)
# x_test, y_test = test.select(FEATURES), test.select(TARGET)
# train_amt = train.select('TXN_AMOUNT_VND').collect().to_series().to_numpy()
# test_amt = test.select('TXN_AMOUNT_VND').collect().to_series().to_numpy()


# In[10]:


cutoff_date = train.select(time_index).min().collect().item()
cutoff_date = pd.Timestamp(cutoff_date).normalize() + pd.Timedelta(days=DAYS_DROP)

valid, fraud = train.filter(pl.col(time_index) >= cutoff_date).select(TARGET).collect().to_series().unique_counts()
print(f"Total transaction: {valid + fraud:,}")
print(f"Fraud transaction: {fraud:,} ({fraud / (valid + fraud) * 100:.4f}%)")

valid, fraud = test.filter(pl.col(time_index) >= cutoff_date).select(TARGET).collect().to_series().unique_counts()
print(f"Total transaction: {valid + fraud:,}")
print(f"Fraud transaction: {fraud:,} ({fraud / (valid + fraud) * 100:.4f}%)")


# In[11]:


train_amt = train.filter(
    pl.col(time_index) >= cutoff_date
).select('TXN_AMOUNT_VND').collect().to_series().to_numpy()
test_amt = test.filter(
    pl.col(time_index) >= cutoff_date
).select('TXN_AMOUNT_VND').collect().to_series().to_numpy()
y_train = train.filter(
    pl.col(time_index) >= cutoff_date
).select(TARGET).collect().to_series().to_numpy()
y_test = test.filter(
    pl.col(time_index) >= cutoff_date
).select(TARGET).collect().to_series().to_numpy()


# #### 6.2 Full Features Model

# In[12]:


builder = Model(
    model_type = model_type,
    model_variant=model_variant
)
model = builder.train(
    data=(train, test),
    features=FEATURES,
    warmup_days=DAYS_DROP,
    params=None,
    use_extmem=False
)


# In[13]:


save_data(
    (model, builder.features),
    f"{model_name}/{model_name}.pkl", "models"
)
save_data(builder.study, f"{model_name}/{model_name}_optuna_study.pkl", "models")


# In[14]:


model, features = load_data(f"{model_name}/{model_name}.pkl", "models")
ytrain_score = model.predict_proba(builder.x_train)
ytest_score = model.predict_proba(builder.x_val)


# In[15]:


precision, recall, thresholds = precision_recall_curve(
    y_test,
    ytest_score
)
idx = recall[1:] >= 0.8
threshold = thresholds[idx][-1]

metrics_train = compute_metrics(
    y_train,
    ytrain_score,
    name='Train',
    # txn_amount=train_amt,
    threshold=threshold
)
metrics_val = compute_metrics(
    y_test,
    ytest_score,
    name='Val',
    # txn_amount=test_amt,
    threshold=threshold
)
print_metrics([metrics_train, metrics_val], "SHORTLIST - Metrics", width=80)

importances = model.get_feature_importance()
feature_imp_df = pd.Series(importances).sort_values(ascending=False)
print(feature_imp_df)


# In[16]:


save_data(
    pd.DataFrame({
        'Thresholds': thresholds,
        'Precision': precision[1:],
        'Recall': recall[1:]
    }),
    f"{model_name}/{model_name}_PRCurve.csv",
    "model_output"
)


# In[17]:


save_data(pd.DataFrame(metrics_train), f"{model_name}/{model_name}_train.csv", "model_output")
save_data(pd.DataFrame(metrics_val), f"{model_name}/{model_name}_val.csv", "model_output")
save_data(feature_imp_df, f"{model_name}/{model_name}_importance.csv", "model_output")


# #### 6.3 Shortlisting steps

# Shortlisting features
# 1. -10 least important ones until list of features <= 100
# 2. -5 least important ones until list of features <= 30

# In[18]:


feature_imp_df = load_data(f"{model_name}/{model_name}_importance.csv", "model_output")
SHORT_LIST = feature_imp_df.get_column(feature_imp_df.columns[0]).to_list()
params = load_data(f"{model_name}/{model_name}_optuna_study.pkl", "models").best_params


# In[19]:


print(len(SHORT_LIST))


# In[20]:


count = 0
step = 10
rows = []
while len(SHORT_LIST) > 100:
    SHORT_LIST = SHORT_LIST[:-step]

    if "builder" not in globals():
        builder = Model(
            model_type = model_type,
            model_variant=f"{model_variant}_shortlist"
        )
    model = builder.train(
        data=(train, test),
        features=SHORT_LIST,
        warmup_days=DAYS_DROP,
        params=params,
        use_extmem=False
    )

    importances = model.get_feature_importance()
    feature_imp_df = pd.Series(importances).sort_values(ascending=False)
    ytrain_score = model.predict_proba(builder.x_train)
    ytest_score = model.predict_proba(builder.x_val)
    rows.append(
        (len(feature_imp_df), average_precision_score(y_train, ytrain_score), average_precision_score(y_test, ytest_score))
    )
    print(
        f"Step {count + 1} changed from {len(SHORT_LIST) + step} -> {len(SHORT_LIST)} features (of which, {len(feature_imp_df)} / {len(SHORT_LIST)} used).\nPRAUC Train={average_precision_score(y_train, ytrain_score)}\nPRAUC Val={average_precision_score(y_test, ytest_score)}"
    )
    SHORT_LIST = feature_imp_df.index.to_list()

    save_data(
        feature_imp_df,
        f"{model_name}/selection/{model_name}_shortlist_importance_step{count}.csv", "model_output"
    )
    count += 1


# In[21]:


step = 5
while len(SHORT_LIST) > 30:
    SHORT_LIST = SHORT_LIST[:-step]

    if "builder" not in globals():
        builder = Model(
            model_type = model_type,
            model_variant=f"{model_variant}_shortlist"
        )
    model = builder.train(
        data=(train, test),
        features=SHORT_LIST,
        warmup_days=DAYS_DROP,
        params=params,
        use_extmem=False
    )

    importances = model.get_feature_importance()
    feature_imp_df = pd.Series(importances).sort_values(ascending=False)
    ytrain_score = model.predict_proba(builder.x_train)
    ytest_score = model.predict_proba(builder.x_val)
    rows.append(
        (len(feature_imp_df), average_precision_score(y_train, ytrain_score), average_precision_score(y_test, ytest_score))
    )
    print(
        f"Step {count + 1} changed from {len(SHORT_LIST) + step} -> {len(SHORT_LIST)} features (of which, {len(feature_imp_df)} / {len(SHORT_LIST)} used).\nPRAUC Train={average_precision_score(y_train, ytrain_score)}\nPRAUC Val={average_precision_score(y_test, ytest_score)}"
    )
    SHORT_LIST = feature_imp_df.index.to_list()

    save_data(
        feature_imp_df,
        f"{model_name}/selection/{model_name}_shortlist_importance_step{count}.csv", "model_output"
    )
    count += 1


# In[22]:


save_data(
    pd.DataFrame(rows, columns=["Number of Features", "Train PRAUC", "Val PRAUC"]),
    f"{model_name}/{model_name}_FSE_performance.csv",
    "model_output"
)


# In[23]:


len(SHORT_LIST)


# In[24]:


if "builder" not in globals():
        builder = Model(
        model_type = model_type,
        model_variant=f"{model_variant}_shortlist"
    )
model = builder.train(
    data=(train, test),
    features=SHORT_LIST,
    warmup_days=DAYS_DROP,
    params=None,
    use_extmem=False
)


# In[25]:


save_data(
    (model, builder.features),
    f"{model_name}/{model_name}_shortlist.pkl", "models"
)
save_data(builder.study, f"{model_name}/{model_name}_shortlist_optuna_study.pkl", "models")


# In[26]:


model, features = load_data(f"{model_name}/{model_name}_shortlist.pkl", "models")
ytrain_score = model.predict_proba(builder.x_train)
ytest_score = model.predict_proba(builder.x_val)


# In[27]:


precision, recall, thresholds = precision_recall_curve(
    test.select(TARGET).collect().to_series().to_numpy(),
    ytest_score
)
idx = recall[1:] >= 0.8
threshold = thresholds[idx][-1]

metrics_train = compute_metrics(
    y_train,
    ytrain_score,
    name='Train',
    txn_amount=train_amt,
    threshold=threshold
)
metrics_val = compute_metrics(
    y_test,
    ytest_score,
    name='Val',
    txn_amount=test_amt,
    threshold=threshold
)
print_metrics([metrics_train, metrics_val], "SHORTLIST - Metrics", width=80)

importances = model.get_feature_importance()
feature_imp_df = pd.Series(importances).sort_values(ascending=False)
print(feature_imp_df)


# In[28]:


save_data(
    pd.DataFrame({
        'Thresholds': thresholds,
        'Precision': precision[1:],
        'Recall': recall[1:]
    }),
    f"{model_name}/{model_name}_shortlist_PRCurve.csv",
    "model_output"
)


# In[29]:


save_data(pd.DataFrame(metrics_train), f"{model_name}/{model_name}_shortlist_train.csv", "model_output")
save_data(pd.DataFrame(metrics_val), f"{model_name}/{model_name}_shortlist_val.csv", "model_output")
save_data(feature_imp_df, f"{model_name}/{model_name}_shortlist_importance.csv", "model_output")


# #### 6.4 Post-model Manual drop

# In[ ]:


model, features = load_data(f"{model_name}/{model_name}_shortlist.pkl", "models")

post_model_manual_drop = [
]
FINAL_LIST = [
    f
    for f in features
    if f not in post_model_manual_drop
]


# In[31]:


if "builder" not in globals():
        builder = Model(
        model_type = model_type,
        model_variant=f"{model_variant}_final"
    )
model = builder.train(
    data=(train, test),
    features=FINAL_LIST,
    warmup_days=DAYS_DROP,
    params=None,
    use_extmem=False
)
save_data(
    (model, builder.features),
    f"{model_name}/{model_name}_final.pkl", "models"
)
save_data(builder.study, f"{model_name}/{model_name}_final_optuna_study.pkl", "models")


# In[32]:


model, features = load_data(f"{model_name}/{model_name}_final.pkl", "models")
ytrain_score = model.predict_proba(builder.dtrain)
ytest_score = model.predict_proba(builder.dval)


# In[33]:


precision, recall, thresholds = precision_recall_curve(
    test.select(TARGET).collect().to_series().to_numpy(),
    ytest_score
)
idx = recall[1:] >= 0.8
threshold = thresholds[idx][-1]

metrics_train = compute_metrics(
    y_train,
    ytrain_score,
    name='Train',
    txn_amount=train_amt,
    threshold=threshold
)
metrics_val = compute_metrics(
    y_test,
    ytest_score,
    name='Val',
    txn_amount=test_amt,
    threshold=threshold
)
print_metrics([metrics_train, metrics_val], "FINAL - Metrics", width=80)

importances = model.get_score(importance_type='gain')
feature_imp_df = pd.Series(importances).sort_values(ascending=False)
print(feature_imp_df)


# In[34]:


save_data(
    pd.DataFrame({
        'Thresholds': thresholds,
        'Precision': precision[1:],
        'Recall': recall[1:]
    }),
    f"{model_name}/{model_name}_final_PRCurve.csv",
    "model_output"
)


# In[35]:


save_data(pd.DataFrame(metrics_train), f"{model_name}/{model_name}_final_train.csv", "model_output")
save_data(pd.DataFrame(metrics_val), f"{model_name}/{model_name}_final_val.csv", "model_output")
save_data(feature_imp_df, f"{model_name}/{model_name}_final_importance.csv", "model_output")


# #### 6.5 (Optional) Retrain / Refit model on Train + Val

# ##### 6.5.1 Refit encoder

# Encoder re-applied for cat cols in final list only.

# In[3]:


from sklearn.preprocessing import TargetEncoder
from category_encoders import CatBoostEncoder


# In[4]:


for suffix in ('final', 'shortlist'):
    try:
        _, features = load_data(f"{model_name}/{model_name}_{suffix}.pkl", "models")
        break
    except FileNotFoundError:
        continue
print(suffix)


# In[5]:


train = load_data(f"train_{DATA_VERSION}", "intermediate", lazy=True)
test = load_data(f"test_{DATA_VERSION}", "intermediate", lazy=True)
train = pl.concat([train, test], how='diagonal_relaxed')

classes = load_data(f"data_classes_{DATA_VERSION}.pkl", 'intermediate')
cols = [f for f in classes['cat_cols'] if f in features]

if cols:
    # enc = TargetEncoder(
    #     target_type='binary',
    #     random_state=model_cfg['global']['global_seed']
    # )
    enc = CatBoostEncoder(
        cols=cols,
        drop_invariant=False,
        return_df=True,
        handle_missing='value',
        handle_unknown='value',
    )
    enc.fit(
        train.select(cols).collect().to_pandas(),
        train.select(TARGET).collect().to_series().to_pandas()
    )
    train = train.collect().with_columns(
        pl.from_pandas(
            enc.transform(train.select(cols).collect().to_pandas())
        )
    )
    save_data(train, f"train_val_cb_{DATA_VERSION}", "model_input")
    save_data(enc, f"{model_name}/encoder_refit_for_{model_name}.pkl", "models")


# ##### 6.5.2 Retrain on Train + Val

# No tuning can be applied here, because tuning hyperparams require a validation set. With the current Val set included in training, no Validation set left
# => Using tuned hyperparams from final model to refit only.

# In[3]:


for suffix in ('final', 'shortlist'):
    try:
        _, features = load_data(f"{model_name}/{model_name}_{suffix}.pkl", "models")
        break
    except FileNotFoundError:
        continue
params = load_data(f"{model_name}/{model_name}_{suffix}_optuna_study.pkl", "models").best_params
params


# In[4]:


train = load_data(f"train_val_cb_{DATA_VERSION}", "model_input", lazy=True)
train = train.filter(pl.col(amt_col).fill_null(0) != 0)

cutoff_date = train.select(time_index).min().collect().item()
cutoff_date = pd.Timestamp(cutoff_date).normalize() + pd.Timedelta(days=DAYS_DROP)

train_amt = train.filter(
    pl.col(time_index) >= cutoff_date
).select('TXN_AMOUNT_VND').collect().to_series().to_numpy()
y_train = train.filter(
    pl.col(time_index) >= cutoff_date
).select(TARGET).collect().to_series().to_numpy()


# In[5]:


if "builder" not in globals():
    builder = Model(
    model_type = model_type,
    model_variant=f"{model_variant}_retrain"
)
model = builder.train(
    data=train,
    features=features,
    warmup_days=DAYS_DROP,
    params=params,
    use_extmem=False,
)

save_data(
    (model, features),
    f"{model_name}/{model_name}_retrain.pkl", "models"
)


# In[7]:


ytrain_score = model.predict_proba(builder.x_train)
test = train.filter(pl.col(time_index) >= pd.Timestamp('2024-09-01'))
test_amt = test.select('TXN_AMOUNT_VND').collect().to_series().to_numpy()
y_test = test.select(TARGET).collect().to_series().to_numpy()
ytest_score = model.predict_proba(test.select(features).collect().to_pandas())


# In[8]:


precision, recall, thresholds = precision_recall_curve(
    test.select(TARGET).collect().to_series().to_numpy(),
    ytest_score
)
# idx = recall[1:] >= 0.8
idx = precision[1:] <= 0.125
threshold = thresholds[idx][-1]

metrics_train = compute_metrics(
    y_train,
    ytrain_score,
    name='Train',
    txn_amount=train_amt,
    threshold=threshold
)
metrics_val = compute_metrics(
    test.select(TARGET).collect().to_series().to_numpy(),
    ytest_score,
    name='Val',
    txn_amount=test_amt,
    threshold=threshold
)
print_metrics([metrics_train, metrics_val], "FINAL - Metrics", width=80)

importances = model.get_feature_importance()
feature_imp_df = pd.Series(importances).sort_values(ascending=False)
print(feature_imp_df)


# In[9]:


save_data(
    pd.DataFrame({
        'Thresholds': thresholds,
        'Precision': precision[1:],
        'Recall': recall[1:]
    }),
    f"{model_name}/{model_name}_retrain_PRCurve.csv",
    "model_output"
)


# In[10]:


save_data(pd.DataFrame(metrics_train), f"{model_name}/{model_name}_retrain_train.csv", "model_output")
save_data(pd.DataFrame(metrics_val), f"{model_name}/{model_name}_retrain_val.csv", "model_output")
save_data(feature_imp_df, f"{model_name}/{model_name}_retrain_importance.csv", "model_output")


# In[ ]:

#!/usr/bin/env python
# coding: utf-8

# # **CARD FRAUD DETECTION**

# ## **1. Introduction**

# #### 1.1 The most common metrics for imbalanced data

# The most common metrics to use for imbalanced datasets are:
# - F1 score
# - Precision
# - Recall
# - AUC score (AUC ROC)
# - Precision-Recall AUC (PR AUC)
# - G-Mean
# 
# It is good practice to track multiple metrics when developing a machine learning model as each highlihts different aspects of model performance.

# #### 1.2 Choosing metrics

# - Are you predicting probabilities?
#   - Is the positive class more important?
#     - Use **Precision-Recall AUC (PR AUC)**
#   - Are both classes equally important?
#     - Use ROC AUC
#   - Do you need probabilities?
#     - Use **Brier Score and Brier Skill Score**
# - Are you predicting class lables?
#   - Are False Negatives and False Positives equally important?
#     - Use F1 Score
#   - Are False Negatives more imporant?
#     - Use F2 Score
#   - Are False Positives more important?
#     - Use **F0.5 Score**
#   - Are both classes important?
#     - Do you have < 80-90% examples for the majority class?
#       - Use Accuracy
#     - Do you have > 80-90% examples for the majority class?
#       - Use **G-Mean**
# 
# From the above decision tree and the problem at hand - which we would like to have the probability score broken down for a more detailed analysis of the predictions post-model - it is suitable to use PR AUC as the main objective of the model, while also keeping tracks on the Brier Score as well as F0.5 and G-Mean

# ## **2. Set-up**

# In[18]:


import pandas as pd
import polars as pl
import xgboost as xgb

from src import Model
# from src_old import Model
from src.core import load_data, save_data
from src.pipeline import INPUT_SCHEMA as schema
from src.utils import compute_metrics, print_metrics, calibration_by_pct, calibration_by_score

from sklearn.metrics import precision_recall_curve, average_precision_score

# DATA_VERSION = schema['db_table']['DATA_VERSION']
DATA_VERSION = 'extra_150'
INDEX = schema['required_columns']['index']
TARGET = schema["required_columns"]["TARGET"]
time_index = schema['required_columns']['time_index']
amt_col = schema["required_columns"]["amt_col"]
metadata_keys = [INDEX, TARGET, amt_col, time_index]
cols_to_drop = sum([f for f in schema['cols_to_drop'].values() if f], [])
DAYS_DROP = 90 # and drop all 180D features, otherwise, drop up to 180 days

# Target column
# Original label: corrected_col = TARGET
# Corrected label: corrected_col = "fraud_corrected_label"
corrected_col = "fraud_corrected_label"
oot_date = pd.Timestamp("2025-11-01")


# In[19]:


model_type = 'catboost'
model_variant = 'baseline'
model_name = f"{model_type}_{model_variant}"


# ## 7. OOT

# #### 7.1 Load OOT data and Encode

# In[20]:


for suffix in ('retrain', 'final'):
    try:
        model, features = load_data(f"{model_name}/{model_name}_{suffix}.pkl", "models")
        break
    except FileNotFoundError:
        continue
print(suffix)


# In[21]:


classes = load_data(f"data_classes_{DATA_VERSION}.pkl", 'intermediate')
cols = [f for f in classes['cat_cols'] if f in features]
print(cols)


# In[22]:


with open(f"extract_from_parquet/features.txt", "w") as f:
    for item in features + metadata_keys:
        f.write(f"{item}\n")


# In[23]:


import subprocess
import sys

cmd = [
    sys.executable,
    "extract_from_parquet/run.py", "-f", "extract_from_parquet/features.txt", "-o", f"data/05_model_input/oot_{model_name}.parquet"
]
result = subprocess.run(
    cmd,
    capture_output=True,
    text=True
)
print(result.stdout)
print(result.stderr)


# In[24]:


# Load enc, optionally add corrected label
oot = load_data(f"oot_{model_name}", "model_input", lazy=True)
# oot = load_data("training_dataset_oot_0331", "model_input", lazy=True)
try:
    corrected_y = load_data(
        "scored_dataset_with_corrected_label", "model_input", lazy=True
    )
    corrected_y = corrected_y.select([INDEX.lower(), "fraud_corrected_label"])
    oot = oot.join(
        corrected_y,
        left_on=INDEX,
        right_on=INDEX.lower()
    )
except Exception as e:
    print(e)

# Check if OOT has all columns required
for col in [f for f in features if f not in oot.collect_schema().names()]:
    print(col)


# In[25]:


if cols:
    enc = load_data(f"{model_name}/encoder_refit_for_{model_name}.pkl", "models")
    oot = oot.collect().with_columns(
        pl.from_pandas(
            enc.transform(oot.select(cols).collect().to_pandas())
        )
    )


# In[26]:


# Remove transaction = 0
oot = oot.with_columns(pl.col(amt_col).fill_null(0)).filter(pl.col(amt_col) != 0)
save_data(oot, f"oot_enc_{model_name}.parquet", "model_input")


# #### 7.2 Eval

# In[27]:


for suffix in ('retrain', 'final'):
    try:
        model, features = load_data(f"{model_name}/{model_name}_{suffix}.pkl", "models")
        break
    except FileNotFoundError:
        continue
print(suffix)


# In[28]:


train = load_data(f"train_cb_{DATA_VERSION}", "model_input", lazy=True)
val = load_data(f"test_cb_{DATA_VERSION}", "model_input", lazy=True)

cutoff_date = train.select(time_index).min().collect().item()
cutoff_date = pd.Timestamp(cutoff_date).normalize() + pd.Timedelta(days=DAYS_DROP)

comb = True
if comb:
    train = pl.concat([train, val], how='diagonal_relaxed').filter(
        pl.col(time_index) >= cutoff_date
    )
val = val.filter(pl.col(time_index) >= cutoff_date)

train_amt = train.select(amt_col).collect().to_series().to_numpy()
val_amt = val.select(amt_col).collect().to_series().to_numpy()


# In[29]:


x = load_data(f"oot_enc_{model_name}", "model_input", lazy=True)
# x = load_data(f"training_dataset_oot_enc_0331", "model_input", lazy=True)
x_amt = x.select(amt_col).collect().to_series().to_numpy()


# In[30]:


ytrain_score = model.predict_proba(train.select(features).collect().to_pandas())


# In[31]:


yval_score = model.predict_proba(val.select(features).collect().to_pandas())


# In[32]:


y_score = model.predict_proba(x.select(features).collect().to_pandas())


# In[33]:


precision, recall, thresholds = precision_recall_curve(
    x.select(corrected_col).collect().to_series().to_numpy(),
    y_score
)


# In[35]:


# idx = recall[1:] >= 0.4
idx = precision[1:] <= 0.125
threshold = thresholds[idx][-1]

metrics = []
metrics.append(
    compute_metrics(
        train.select(TARGET).collect().to_series().to_numpy(), ytrain_score,
        name='Train', txn_amount=train_amt, threshold=threshold
    )
)
metrics.append(
    compute_metrics(
        val.select(TARGET).collect().to_series().to_numpy(), yval_score,
        name='Val', txn_amount=val_amt, threshold=threshold
    )
)
metrics.append(
    compute_metrics(
        x.select(corrected_col).collect().to_series().to_numpy(), y_score,
        name='OOT', txn_amount=x_amt, threshold=threshold
    )
)

print_metrics(metrics, "SHORTLIST - Metrics", width=90)

importances = model.get_feature_importance()
feature_imp_df = pd.Series(importances).sort_values(ascending=False)
print(feature_imp_df)


# In[11]:


save_data(
    pl.DataFrame({
        'Thresholds': thresholds,
        'Precision': precision[1:],
        'Recall': recall[1:]
    }),
    f"{model_name}/{model_name}_retrain_PRCurve.parquet",
    "model_output",
    compression_level=22
)


# In[12]:


save_data(pd.DataFrame(metrics), f"{model_name}/{model_name}_retrain_metrics.csv", "model_output")
save_data(feature_imp_df, f"{model_name}/{model_name}_retrain_importance.csv", "model_output")


# In[14]:


preds = pl.concat(
    [x.select(INDEX).collect(), pl.DataFrame({'Fraud Raw Odds': y_score})],
    how='horizontal'
)
preds = preds.with_columns(
    (pl.col('Fraud Raw Odds') >= threshold).alias('Predicted Fraud')
)
save_data(preds, f"{model_name}/{model_name}_OOT_predictions.parquet", "model_output")


# In[ ]:


calibration_by_pct(
    x.select(corrected_col).collect().to_series().to_numpy(), y_score,
    # cutoffs=[0.000884, 0.000554, 0.000383, 0.000133]
)


# In[ ]:


calib_table = calibration_by_score(
    y.select(corrected_col).collect().to_series().to_numpy(),
    y_score,
    x_amt,
    gap=5
)
calib_table


# In[ ]:


save_data(calib_table, f"{model_name}/{model_name}_OOT_score_table.csv", "reporting")
details = calibration_by_score( 
    y.select(corrected_col).collect().to_series().to_numpy(),
    y_score, x_amt, gap=1
)
save_data(details, f"{model_name}/{model_name}_OOT_score_table_1.csv", "reporting")


# #### 7.3 Train Test Calib table

# ##### Train

# In[ ]:


save_data(pd.DataFrame(ytrain_score), f"{model_name}/{model_name}_train_prediction.csv", "model_output")


# In[ ]:


calibration_by_pct(y_train.collect().to_series().to_numpy(), ytrain_score)


# In[ ]:


train_table = calibration_by_score(
    y_train.select(TARGET).collect().to_series().to_numpy(),
    ytrain_score, train_amt, gap=5
)
train_table


# In[ ]:


save_data(train_table, f"{model_name}/{model_name}_Train_score_table.csv", "reporting")
details = calibration_by_score(
    y_train.select(TARGET).collect().to_series().to_numpy(),
    ytrain_score, train_amt, gap=1
)
save_data(details, f"{model_name}/{model_name}_Train_score_table_1.csv", "reporting")


# ##### Val

# In[ ]:


save_data(pd.DataFrame(yval_score), f"{model_name}/{model_name}_Val_prediction.csv", "model_output")


# In[ ]:


calibration_by_pct(y_val.collect().to_series().to_numpy(), yval_score)


# In[ ]:


val_table = calibration_by_score(
    y_val.select(TARGET).collect().to_series().to_numpy(),
    yval_score, val_amt, gap=5
)
val_table


# In[ ]:


save_data(val_table, f"{model_name}/{model_name}_Val_score_table.csv", "reporting")
details = calibration_by_score(
    y_val.select(TARGET).collect().to_series().to_numpy(),
    yval_score, val_amt, gap=1
)
save_data(details, f"{model_name}/{model_name}_Val_score_table_1.csv", "reporting")


# ##### Test

# In[14]:


save_data(pd.DataFrame(ytest_score), f"{model_name}/{model_name}_Test_sampled_prediction.csv", "model_output")


# In[15]:


calibration_by_pct(y_test.collect().to_series().to_numpy(), ytest_score)


# In[16]:


test_table = calibration_by_score(
    y_test.select(TARGET).collect().to_series().to_numpy(),
    ytest_score, test_amt, gap=5
)
test_table


# In[17]:


save_data(test_table, f"{model_name}/{model_name}_Test_sampled_score_table.csv", "reporting")
details = calibration_by_score(
    y_test.select(TARGET).collect().to_series().to_numpy(),
    ytest_score, test_amt, gap=1
)
save_data(details, f"{model_name}/{model_name}_Test_sampled_score_table_1.csv", "reporting")


# In[ ]:


dtrain = xgb.DMatrix(data=x_train[model.feature_names], label=y_train)


# ## SHAP

# In[ ]:


shap_values = model.predict(dtrain, pred_contribs=True)


# In[ ]:


shap_df = pd.DataFrame(
    shap_values[:, :-1],
    columns=dtrain.feature_names
)
expected_value = shap_values[0, -1]
mean_shap = shap_df.mean().sort_values(key=abs, ascending=False)


# In[ ]:


global_importance = shap_df.abs().mean().sort_values(ascending=False)
global_importance


# In[ ]:


import shap
import matplotlib.pyplot as plt

shap.plots.waterfall(
    shap.Explanation(
        values=mean_shap.values,
        base_values=expected_value,
        data=None,
        feature_names=mean_shap.index,
        show=False
    )
)
plt.savefig('shap_waterfall.png', dpi=300, bbox_inches='tight')


# In[ ]:







