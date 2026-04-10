"""
run_balanced_pipeline_and_dashboard.py

- Loads college_students_dropout_data.xlsx
- Engineers features
- Creates adaptive proxy labels (ensures a reasonable number of positive samples)
- Balances dataset with SMOTE (if applicable)
- Tunes & trains a RandomForest (GridSearch)
- Saves model & augmented CSV
- Builds a Bokeh dashboard showing predicted risk and feature importance

Outputs:
- /mnt/data/student_master_with_predictions_balanced.csv
- /mnt/data/dropout_model_balanced.joblib
- /mnt/data/student_dropout_dashboard_model_balanced.html

Requires:
pip install pandas numpy scikit-learn joblib bokeh openpyxl imbalanced-learn
"""

import os
import hashlib
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from math import pi

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import classification_report, roc_auc_score
import joblib

# imbalanced-learn
from imblearn.over_sampling import SMOTE

# Bokeh dashboard pieces
from bokeh.io import save
from bokeh.plotting import figure
from bokeh.models import (ColumnDataSource, DataTable, TableColumn, NumberFormatter,
                          MultiSelect, Div, CustomJS)
from bokeh.layouts import column, row
from bokeh.palettes import viridis

# -----------------------------
# Config / paths
# -----------------------------
DATA_FILE = r"f:\\final projectvisualisataon\college_students_dropout_data.xlsx"
OUT_CSV = r"f:\\final projectvisualisataon\student_master_with_predictions_balanced.csv"
OUT_MODEL = r"f:\\final projectvisualisataon\dropout_model_balanced.joblib"
OUT_HTML = r"f:\\final projectvisualisataon\student_dropout_dashboard_model_balanced.html"

if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(f"Dataset not found at {DATA_FILE}")

# -----------------------------
# 1) Load & basic cleaning
# -----------------------------
df = pd.read_excel(DATA_FILE)
work = df.copy()

# normalize column names that might vary
# We'll assume there is Student_ID, Avg_Attendance_%, Interest_Level, Fees_Overdue and various subject columns
# Keep a list of known meta columns and treat others as potential subject/score columns
meta_cols = {
    'Student_ID', 'Name', 'Course', 'Avg_Attendance_%', 'Fees_Overdue',
    'Interest_Level', 'Dropout_Risk_Reason'
}
# identify numeric-looking columns as subject marks
candidate_cols = [c for c in work.columns if c not in meta_cols]
# coerce to numeric where possible
for c in candidate_cols:
    work[c] = pd.to_numeric(work[c], errors='coerce')
# now subject columns are numeric ones among candidates
subject_cols = [c for c in candidate_cols if pd.api.types.is_numeric_dtype(work[c])]

# Derived features from subjects
if len(subject_cols) > 0:
    work['Avg_Score'] = work[subject_cols].mean(axis=1)
    work['Score_STD'] = work[subject_cols].std(axis=1).fillna(0)
    work['Num_Failed'] = (work[subject_cols] < 40).sum(axis=1)
    work['Max_Score'] = work[subject_cols].max(axis=1)
    work['Min_Score'] = work[subject_cols].min(axis=1).fillna(0)
else:
    work['Avg_Score'] = np.nan
    work['Score_STD'] = 0
    work['Num_Failed'] = 0
    work['Max_Score'] = np.nan
    work['Min_Score'] = np.nan

# attendance, fees, interest
work['Attendance_Pct'] = pd.to_numeric(work.get('Avg_Attendance_%'), errors='coerce').fillna(0)
work['Fees_Overdue'] = pd.to_numeric(work.get('Fees_Overdue'), errors='coerce').fillna(0)
work['Interest_Level'] = pd.to_numeric(work.get('Interest_Level'), errors='coerce').fillna(3)
work['Fees_Overdue_Flag'] = np.where(work['Fees_Overdue'] > 0, 1, 0)

# anonymize IDs (display only)
def anon_id(x):
    if pd.isna(x): x = "NA"
    return hashlib.sha1(str(x).encode('utf-8')).hexdigest()[:10]
work['Anon_ID'] = work.get('Student_ID').apply(anon_id)

# Interest label textual
def interest_label(v):
    if pd.isna(v): return 'Unknown'
    if v <= 2: return 'Low'
    if v == 3: return 'Medium'
    if v >= 4: return 'High'
    return 'Unknown'
work['Interest_Label'] = work['Interest_Level'].apply(interest_label)

# -----------------------------
# 2) Adaptive proxy labeling
# -----------------------------
# We'll compute a numeric 'risk_score' from simple signals, then choose positives either via threshold or top-percentile
def compute_risk_score(row):
    score = 0.0
    # these weights are tunable
    if row['Attendance_Pct'] < 70: score += 1.25
    if row['Num_Failed'] >= 2: score += 1.5
    if row['Fees_Overdue_Flag'] == 1: score += 0.8
    if not np.isnan(row['Avg_Score']) and row['Avg_Score'] < 50: score += 1.0
    if row['Interest_Level'] <= 2: score += 0.9
    # add volatility component
    if row.get('Score_STD', 0) > 10: score += 0.5
    return score

work['Risk_Score_Rule'] = work.apply(compute_risk_score, axis=1)

# We'll attempt to label positives with threshold first
initial_threshold = 2.0
work['Proxy_Dropout_Label'] = (work['Risk_Score_Rule'] >= initial_threshold).astype(int)

# If too few positives (e.g., < min_pos), we'll take top-k percent
min_positives = max(30, int(len(work) * 0.03))  # at least 30 positives or 3% whichever greater
current_pos = int(work['Proxy_Dropout_Label'].sum())

if current_pos < min_positives:
    # compute top percentile cutoff
    top_pct = min(0.10, max(0.03, min_positives / len(work)))  # try up to top 10%
    cutoff = work['Risk_Score_Rule'].quantile(1 - top_pct)
    work['Proxy_Dropout_Label'] = (work['Risk_Score_Rule'] >= cutoff).astype(int)
    current_pos = int(work['Proxy_Dropout_Label'].sum())

# If still too few (very small datasets), expand more aggressively
if current_pos < 10:
    cutoff = work['Risk_Score_Rule'].quantile(0.75)
    work['Proxy_Dropout_Label'] = (work['Risk_Score_Rule'] >= cutoff).astype(int)
    current_pos = int(work['Proxy_Dropout_Label'].sum())

print(f"Proxy labeling: {current_pos} positive samples out of {len(work)} total")

# -----------------------------
# 3) Feature matrix & scaling
# -----------------------------
feature_cols = [
    'Attendance_Pct', 'Avg_Score', 'Score_STD', 'Num_Failed',
    'Fees_Overdue', 'Fees_Overdue_Flag', 'Interest_Level', 'Max_Score', 'Min_Score', 'Risk_Score_Rule'
]
feature_cols = [c for c in feature_cols if c in work.columns]

X = work[feature_cols].fillna(0).values
y = work['Proxy_Dropout_Label'].values

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 4) Balance with SMOTE if minority exists
# -----------------------------
pos_count = int(y.sum())
neg_count = len(y) - pos_count
print(f"Before balancing - pos: {pos_count}, neg: {neg_count}")

X_res, y_res = X_scaled, y

if pos_count > 1 and pos_count < neg_count:
    try:
        sm = SMOTE(random_state=42, n_jobs=-1)
        X_res, y_res = sm.fit_resample(X_scaled, y)
        print(f"After SMOTE - pos: {int(sum(y_res))}, neg: {len(y_res)-int(sum(y_res))}")
    except Exception as e:
        print("SMOTE failed or not applicable:", str(e))
else:
    print("SMOTE not applied (insufficient positives or already balanced)")

# -----------------------------
# 5) Train/test split (on resampled data) and model tuning
# -----------------------------
# Keep a small held-out test set from the original (not resampled) distribution for evaluation
X_hold, X_eval, y_hold, y_eval = train_test_split(X_scaled, y, test_size=0.18, random_state=42, stratify=y if pos_count>1 else None)

# Train on resampled (X_res, y_res), evaluate on holdout (X_eval)
param_grid = {
    'n_estimators': [150, 300],
    'max_depth': [None, 12, 20],
    'min_samples_split': [2, 5],
}
base = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1)
grid = GridSearchCV(base, param_grid, scoring='roc_auc', cv=3, n_jobs=-1, verbose=0)
grid.fit(X_res, y_res)

best = grid.best_estimator_
print("Best params:", grid.best_params_)

# Evaluate on holdout (if possible)
y_eval_pred = best.predict(X_eval)
y_eval_proba = best.predict_proba(X_eval)[:,1] if hasattr(best, "predict_proba") else best.predict(X_eval)

if len(np.unique(y_eval)) > 1:
    try:
        auc = roc_auc_score(y_eval, y_eval_proba)
    except:
        auc = None
    print("Holdout ROC-AUC:", auc)
    print("Classification report (holdout):")
    print(classification_report(y_eval, y_eval_pred))
else:
    print("Holdout set has only one class; cannot compute ROC/AUC reliably.")

# -----------------------------
# 6) Save model & scaler
# -----------------------------
joblib.dump({'model': best, 'scaler': scaler, 'features': feature_cols}, OUT_MODEL)
print("Saved model to", OUT_MODEL)

# -----------------------------
# 7) Apply model to full dataset & derive predictions
# -----------------------------
proba_all = best.predict_proba(scaler.transform(X))[:,1] if hasattr(best, "predict_proba") else best.predict(scaler.transform(X))
work['Predicted_Prob'] = proba_all
work['Composite_Score'] = (work['Predicted_Prob'] * 100).round(1)

def risk_bucket(p):
    if p > 0.70: return 'High'
    elif p > 0.40: return 'Medium'
    else: return 'Low'
work['Predicted_Risk'] = work['Predicted_Prob'].apply(risk_bucket)

# Feature importance
fi = best.feature_importances_
fi_df = pd.DataFrame({'feature': feature_cols, 'importance': fi}).sort_values('importance', ascending=False)

# Save augmented CSV
save_cols = ['Anon_ID', 'Student_ID', 'Course', 'Attendance_Pct', 'Avg_Score', 'Num_Failed',
             'Fees_Overdue', 'Interest_Level', 'Risk_Score_Rule',
             'Proxy_Dropout_Label', 'Predicted_Prob', 'Composite_Score', 'Predicted_Risk']
for c in save_cols:
    if c not in work.columns:
        work[c] = np.nan

work[save_cols].to_csv(OUT_CSV, index=False)
print("Saved augmented CSV to", OUT_CSV)

# -----------------------------
# 8) Build Bokeh dashboard (integrated)
# -----------------------------
data_for_bokeh = work.copy()
source = ColumnDataSource(data_for_bokeh)
source_visible = ColumnDataSource(data_for_bokeh)

# KPIs
total_students = len(data_for_bokeh)
avg_attendance = data_for_bokeh['Attendance_Pct'].mean()
high_risk_count = (data_for_bokeh['Predicted_Risk'] == 'High').sum()
medium_risk_count = (data_for_bokeh['Predicted_Risk'] == 'Medium').sum()
low_risk_count = (data_for_bokeh['Predicted_Risk'] == 'Low').sum()

kpi_style = "display:inline-block; margin:8px 16px; padding:12px 14px; border-radius:8px; background:#f7f7fb; border:1px solid #e6e6f0; font-family:Inter,Arial; font-size:16px; color:#2a2a2a;"
kpi_html = (
    f'<div style="{kpi_style}"><div>Total Students</div><div style="font-weight:bold;font-size:22px;">{total_students}</div></div>'
    f'<div style="{kpi_style}"><div>Avg. Attendance</div><div style="font-weight:bold;font-size:22px;">{avg_attendance:.1f}%</div></div>'
    f'<div style="{kpi_style}"><div>High Risk</div><div style="font-weight:bold;font-size:22px;color:#c0392b;">{high_risk_count}</div></div>'
    f'<div style="{kpi_style}"><div>Medium Risk</div><div style="font-weight:bold;font-size:22px;color:#f39c12;">{medium_risk_count}</div></div>'
    f'<div style="{kpi_style}"><div>Low Risk</div><div style="font-weight:bold;font-size:22px;color:#27ae60;">{low_risk_count}</div></div>'
)
div_kpis = Div(text=kpi_html)

# Donut interest
def get_interest_data(df_in):
    interest_counts = df_in['Interest_Label'].value_counts().reindex(['High','Medium','Low']).fillna(0)
    data = pd.DataFrame({'category': interest_counts.index, 'count': interest_counts.values})
    total = data['count'].sum()
    data['angle'] = data['count'] / total * 2 * pi if total>0 else 0
    data['color'] = ['#2980b9', '#f39c12', '#c0392b']
    data['end_angle'] = data['angle'].cumsum()
    data['start_angle'] = data['end_angle'].shift(1).fillna(0)
    return data
interest_source = ColumnDataSource(get_interest_data(data_for_bokeh))

# Risk distribution bar
risk_counts = data_for_bokeh['Predicted_Risk'].value_counts().reindex(['High','Medium','Low']).fillna(0)
risk_data = pd.DataFrame({'risk': risk_counts.index, 'count': risk_counts.values})
risk_data['color'] = ['#c0392b','#f39c12','#27ae60']
risk_source = ColumnDataSource(risk_data)

p_risk_bar = figure(height=300, width=520, title='Predicted Risk Distribution', toolbar_location=None, x_range=risk_data['risk'].tolist())
p_risk_bar.vbar(x='risk', top='count', width=0.7, color='color', source=risk_source)
p_risk_bar.y_range.start = 0

# Feature importance chart
fi_source = ColumnDataSource(fi_df)
p_fi = figure(y_range=fi_df['feature'].tolist()[::-1], height=300, width=520, title='Model Feature Importance', toolbar_location=None)
p_fi.hbar(y='feature', right='importance', height=0.6, source=fi_source)

# Attendance vs Prob scatter
p_scatter = figure(height=350, width=1020, title='Attendance % vs Predicted Dropout Probability',
                   x_axis_label='Attendance %', y_axis_label='Predicted Prob (0-1)',
                   tools='pan,wheel_zoom,box_zoom,reset,hover',
                   tooltips=[('Anon_ID','@Anon_ID'), ('Course','@Course'), ('Prob','@Predicted_Prob')])
p_scatter.scatter(x='Attendance_Pct', y='Predicted_Prob', size=9, source=source_visible, alpha=0.7, color="#e74c3c")

# Data table with predictions
columns = [
    TableColumn(field='Anon_ID', title='Anon ID'),
    TableColumn(field='Course', title='Course'),
    TableColumn(field='Attendance_Pct', title='Attendance %', formatter=NumberFormatter(format='0.0')),
    TableColumn(field='Avg_Score', title='Avg Score', formatter=NumberFormatter(format='0.0')),
    TableColumn(field='Num_Failed', title='Failed Subjects'),
    TableColumn(field='Fees_Overdue', title='Fees Overdue'),
    TableColumn(field='Risk_Score_Rule', title='Rule Risk Score', formatter=NumberFormatter(format='0.0')),
    TableColumn(field='Predicted_Prob', title='Predicted Prob', formatter=NumberFormatter(format='0.00')),
    TableColumn(field='Composite_Score', title='Composite Score'),
    TableColumn(field='Predicted_Risk', title='Risk Level'),
]
data_table = DataTable(source=source_visible, columns=columns, height=380, width=1020, index_position=None)

# Filters
fees_filter = MultiSelect(title='Fees Overdue (1=yes,0=no)', value=['1','0'], options=['1','0'])
interest_filter = MultiSelect(title='Interest Level', value=['High','Medium','Low','Unknown'], options=['High','Medium','Low','Unknown'])
course_filter = MultiSelect(title='Course', value=sorted(data_for_bokeh['Course'].fillna('Unknown').unique().tolist()), options=sorted(data_for_bokeh['Course'].fillna('Unknown').unique().tolist()))
risk_filter = MultiSelect(title='Predicted Risk', value=['High','Medium','Low'], options=['High','Medium','Low'])

# JS callback
callback = CustomJS(args=dict(
    source=source,
    source_visible=source_visible,
    interest_source=interest_source,
    risk_source=risk_source,
    p_risk_bar=p_risk_bar,
    fees_filter=fees_filter,
    interest_filter=interest_filter,
    course_filter=course_filter,
    risk_filter=risk_filter
), code="""
    const data = source.data;
    const n = data.Anon_ID.length;
    const new_data = {};
    for (const key in data) { new_data[key] = []; }

    const fees_vals = fees_filter.value;
    const interest_vals = interest_filter.value;
    const course_vals = course_filter.value;
    const risk_vals = risk_filter.value;

    for (let i = 0; i < n; i++) {
        const fees_flag = String(data.Fees_Overdue_Flag[i]);
        const interest_label = data.Interest_Label[i] ? data.Interest_Label[i] : 'Unknown';
        const course = data.Course[i] ? data.Course[i] : 'Unknown';
        const risk = data.Predicted_Risk[i];

        const is_fees = fees_vals.includes(fees_flag);
        const is_interest = interest_vals.includes(interest_label);
        const is_course = course_vals.includes(course);
        const is_risk = risk_vals.includes(risk);

        if (is_fees && is_interest && is_course && is_risk) {
            for (const key in data) { new_data[key].push(data[key][i]); }
        }
    }
    source_visible.data = new_data;
    source_visible.change.emit();

    // update interest donut
    const interest_counts = { 'High': 0, 'Medium': 0, 'Low': 0 };
    for (const level of new_data.Interest_Label) {
        if (level in interest_counts) { interest_counts[level]++; }
    }
    const interest_total = interest_counts.High + interest_counts.Medium + interest_counts.Low;
    const angles = [interest_counts.High, interest_counts.Medium, interest_counts.Low].map(c => interest_total > 0 ? (c / interest_total) * 2 * Math.PI : 0);
    let end_angle = 0;
    const start_angles = [], end_angles = [];
    for (const angle of angles) {
        start_angles.push(end_angle);
        end_angle += angle;
        end_angles.push(end_angle);
    }
    interest_source.data['start_angle'] = start_angles;
    interest_source.data['end_angle'] = end_angles;
    interest_source.data['count'] = [interest_counts.High, interest_counts.Medium, interest_counts.Low];
    interest_source.change.emit();

    // update risk bar
    const risk_counts = {'High':0,'Medium':0,'Low':0};
    for (const r of new_data.Predicted_Risk) {
        risk_counts[r] = (risk_counts[r] || 0) + 1;
    }
    const risks = ['High','Medium','Low'];
    const counts = risks.map(r => risk_counts[r] || 0);
    const colors = ['#c0392b','#f39c12','#27ae60'];
    risk_source.data = {'risk': risks, 'count': counts, 'color': colors};
    p_risk_bar.x_range.factors = risks;
    risk_source.change.emit();
""")

for w in [fees_filter, interest_filter, course_filter, risk_filter]:
    w.js_on_change('value', callback)

controls = column(course_filter, risk_filter, fees_filter, interest_filter, width=260)
charts = row(p_risk_bar, p_fi)
main_layout = column(
    Div(text='<h2>Student Dropout Risk Dashboard (Balanced ML)</h2><div style="color:#666;">Model trained on proxy labels which were adaptively created to ensure learnable positive examples. Replace proxy labels with historical dropout labels for best results.</div>'),
    div_kpis,
    row(controls, charts),
    p_scatter,
    Div(text='<h3>Student Details (Anon ID shown)</h3>'),
    data_table,
    sizing_mode='scale_width'
)

save(main_layout, filename=OUT_HTML, title='Student Dropout Risk Dashboard (Balanced Model)')
print("Dashboard saved to", OUT_HTML)

# -----------------------------
# 9) Final summary print
# -----------------------------
print("Finished. Outputs:")
print(" - Augmented CSV:", OUT_CSV)
print(" - Model file:", OUT_MODEL)
print(" - Dashboard HTML:", OUT_HTML)
