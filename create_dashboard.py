# Build an interactive, self-contained HTML dashboard for the student dropout dataset
# - V7: Adds hover tooltip to the bar chart

import pandas as pd
import numpy as np
from math import pi

# Plotting/Interactive
from bokeh.io import save
from bokeh.plotting import figure
from bokeh.models import (ColumnDataSource, DataTable, TableColumn, NumberFormatter,
                          HTMLTemplateFormatter, MultiSelect, Div, CustomJS)
from bokeh.layouts import column, row
from bokeh.palettes import viridis

# --- 1. DATA LOADING AND PREPARATION ---
file_path = './college_students_dropout_data.xlsx'
try:
    df = pd.read_excel(file_path)
except FileNotFoundError:
    print(f"Error: The data file was not found at '{file_path}'")
    print("Please make sure the Excel file is in the same folder as the script.")
    exit()

work = df.copy()

# Standardize column names
work['Attendance_Pct'] = pd.to_numeric(work.get('Avg_Attendance_%'), errors='coerce')
work['Interest_Level'] = pd.to_numeric(work.get('Interest_Level'), errors='coerce')
work['Fees_Overdue'] = pd.to_numeric(work.get('Fees_Overdue'), errors='coerce')

# Create new categorical/flag columns for filtering
def interest_label(v):
    if pd.isna(v): return 'Unknown'
    if v <= 2: return 'Low'
    if v == 3: return 'Medium'
    if v >= 4: return 'High'
    return 'Unknown'
work['Interest_Label'] = work['Interest_Level'].apply(interest_label)
work['Fees_Overdue_Flag'] = np.where(work['Fees_Overdue'].fillna(0) > 0, 'Yes', 'No')

# Clean up core categorical columns
work['Course'] = work.get('Course', 'Unknown').fillna('Unknown').astype(str)
work['Student_ID'] = work.get('Student_ID', 'N/A').astype(str)
work['Dropout_Risk_Reason'] = work.get('Dropout_Risk_Reason', 'Unknown').fillna('Unknown').astype(str)


# --- 2. KPIS AND WIDGETS ---
total_students = len(work)
fees_overdue_count = (work['Fees_Overdue_Flag'] == 'Yes').sum()
low_interest_count = (work['Interest_Label'] == 'Low').sum()
avg_attendance = work['Attendance_Pct'].mean()

source = ColumnDataSource(work)
source_visible = ColumnDataSource(work)

# Widgets
fees_flags = ['Yes', 'No']
interest_opts = ['High', 'Medium', 'Low', 'Unknown']
course_opts = sorted(work['Course'].unique().tolist())
reason_opts = sorted(work['Dropout_Risk_Reason'].unique().tolist())

fees_filter = MultiSelect(title='Fees Overdue', value=fees_flags, options=fees_flags)
interest_filter = MultiSelect(title='Interest Level', value=interest_opts, options=interest_opts)
course_filter = MultiSelect(title='Course', value=course_opts, options=course_opts)
reason_filter = MultiSelect(title='Dropout Risk Reason', value=reason_opts, options=reason_opts)

kpi_style = "display:inline-block; margin:8px 16px; padding:14px 18px; border-radius:10px; background:#f7f7fb; border:1px solid #e6e6f0; font-family:Inter,Arial; font-size:18px; color:#2a2a2a;"
kpi_html = (
    f'<div style="{kpi_style}"><div>Total Students</div><div style="font-weight:bold;font-size:28px;">{total_students}</div></div>'
    f'<div style="{kpi_style}"><div>Avg. Attendance</div><div style="font-weight:bold;font-size:28px;">{avg_attendance:.2f}%</div></div>'
    f'<div style="{kpi_style}"><div>Fees Overdue</div><div style="font-weight:bold;font-size:28px;">{fees_overdue_count}</div></div>'
    f'<div style="{kpi_style}"><div>Low Interest</div><div style="font-weight:bold;font-size:28px;">{low_interest_count}</div></div>'
)
div_kpis = Div(text=kpi_html)


# --- 3. CHARTS AND TABLE ---

# Chart 1: Donut Chart for Interest Level
def get_interest_data(df_in):
    interest_counts = df_in['Interest_Label'].value_counts().reindex(['High', 'Medium', 'Low']).fillna(0)
    data = pd.DataFrame({'category': interest_counts.index, 'count': interest_counts.values})
    data['angle'] = data['count'] / data['count'].sum() * 2 * pi if data['count'].sum() > 0 else 0
    data['color'] = ['#2980b9', '#f39c12', '#c0392b'] # High=Blue, Medium=Orange, Low=Red
    data['end_angle'] = data['angle'].cumsum()
    data['start_angle'] = data['end_angle'].shift(1).fillna(0)
    return data

interest_source = ColumnDataSource(get_interest_data(work))
donut_tooltips = [("Interest Level", "@category"), ("Number of Students", "@count")]
p_donut_interest = figure(height=350, width=320, title='Student Interest Level Distribution',
                          toolbar_location=None, tools='hover', tooltips=donut_tooltips)
p_donut_interest.annular_wedge(x=0, y=1, inner_radius=0.15, outer_radius=0.3,
                               start_angle='start_angle', end_angle='end_angle',
                               color='color', legend_field='category', source=interest_source)
p_donut_interest.axis.visible = False; p_donut_interest.grid.visible = False
p_donut_interest.legend.label_text_font_size = '9pt'


# Chart 2: Bar Chart for Dropout Risk Reason
def get_reason_data(df_in):
    reason_counts = df_in['Dropout_Risk_Reason'].value_counts()
    data = pd.DataFrame({'reason': reason_counts.index, 'count': reason_counts.values}).sort_values('reason')
    data['color'] = viridis(len(data)) if len(data) > 0 else []
    return data

reason_source = ColumnDataSource(get_reason_data(work))
# CHANGED: Added tooltips for the bar chart
bar_tooltips = [
    ("Reason", "@reason"),
    ("Number of Students", "@count")
]
# CHANGED: Added tools='hover' and the tooltips
p_bar_reasons = figure(x_range=sorted(reason_source.data['reason']), height=350, width=680, title="Dropout Risk Reasons by Count",
                       toolbar_location=None, tools="hover", tooltips=bar_tooltips, x_axis_label="Reason", y_axis_label="Number of Students")
p_bar_reasons.vbar(x='reason', top='count', width=0.8, source=reason_source, line_color='white', fill_color='color')
p_bar_reasons.xgrid.grid_line_color = None; p_bar_reasons.y_range.start = 0; p_bar_reasons.xaxis.major_label_orientation = pi/6

# Chart 3: Scatter Plot for Attendance vs. Interest
p_scatter = figure(height=350, width=1020, title='Attendance vs. Lack of Interest', x_axis_label='Attendance %', y_axis_label='Interest Level',
                   tools='pan,wheel_zoom,box_zoom,reset,hover', tooltips=[('Student', '@Student_ID'), ('Interest', '@Interest_Level'), ('Reason', '@Dropout_Risk_Reason')])
p_scatter.scatter(x='Attendance_Pct', y='Interest_Level', size=9, source=source_visible, alpha=0.7, color="#e74c3c")

# Data Table
columns = [
    TableColumn(field='Student_ID', title='Student ID'),
    TableColumn(field='Dropout_Risk_Reason', title='Dropout Risk Reason'),
    TableColumn(field='Interest_Label', title='Interest Level'),
    TableColumn(field='Attendance_Pct', title='Attendance %', formatter=NumberFormatter(format='0.0')),
    TableColumn(field='Fees_Overdue_Flag', title='Fees Overdue'),
    TableColumn(field='Course', title='Course')
]
data_table = DataTable(source=source_visible, columns=columns, height=360, width=1020, index_position=None)

# --- 4. JAVASCRIPT CALLBACK ---
callback = CustomJS(args=dict(
    source=source,
    source_visible=source_visible,
    interest_source=interest_source,
    reason_source=reason_source,
    p_bar_reasons=p_bar_reasons,
    fees_filter=fees_filter,
    interest_filter=interest_filter,
    course_filter=course_filter,
    reason_filter=reason_filter
), code="""
    const data = source.data;
    const n = data.Student_ID.length;
    const new_data = {};
    for (const key in data) { new_data[key] = []; }

    const fees_vals = fees_filter.value;
    const interest_vals = interest_filter.value;
    const course_vals = course_filter.value;
    const reason_vals = reason_filter.value;

    for (let i = 0; i < n; i++) {
        const is_fees = fees_vals.includes(data.Fees_Overdue_Flag[i]);
        const is_interest = interest_vals.includes(data.Interest_Label[i]);
        const is_course = course_vals.includes(data.Course[i]);
        const is_reason = reason_vals.includes(data.Dropout_Risk_Reason[i]);

        if (is_fees && is_interest && is_course && is_reason) {
            for (const key in data) { new_data[key].push(data[key][i]); }
        }
    }
    source_visible.data = new_data;
    source_visible.change.emit();

    const pi = Math.PI;

    // 1. Interest Donut Chart
    const interest_counts = { 'High': 0, 'Medium': 0, 'Low': 0 };
    for (const level of new_data.Interest_Label) {
        if (level in interest_counts) { interest_counts[level]++; }
    }
    const interest_total = interest_counts.High + interest_counts.Medium + interest_counts.Low;
    const interest_angles = [interest_counts.High, interest_counts.Medium, interest_counts.Low].map(c => interest_total > 0 ? (c / interest_total) * 2 * pi : 0);
    let end_angle = 0;
    const start_angles = [], end_angles = [];
    for (const angle of interest_angles) {
        start_angles.push(end_angle);
        end_angle += angle;
        end_angles.push(end_angle);
    }
    interest_source.data['start_angle'] = start_angles;
    interest_source.data['end_angle'] = end_angles;
    interest_source.data['count'] = [interest_counts.High, interest_counts.Medium, interest_counts.Low];
    interest_source.change.emit();


    // 2. Reason Bar Chart
    const reason_counts = {};
    for (const reason of new_data.Dropout_Risk_Reason) {
        reason_counts[reason] = (reason_counts[reason] || 0) + 1;
    }
    const all_reasons = [...new Set(source.data.Dropout_Risk_Reason)].sort();
    const full_color_palette = Bokeh.Palettes.Viridis[all_reasons.length > 2 ? all_reasons.length : 3] || [];
    const color_map = new Map();
    for (let i = 0; i < all_reasons.length; i++) { color_map.set(all_reasons[i], full_color_palette[i]); }
    
    const reasons = Object.keys(reason_counts).sort();
    const counts = reasons.map(r => reason_counts[r]);
    const colors = reasons.map(r => color_map.get(r));

    reason_source.data = {'reason': reasons, 'count': counts, 'color': colors };
    p_bar_reasons.x_range.factors = reasons;
    reason_source.change.emit();
""")

for filter_widget in [fees_filter, interest_filter, course_filter, reason_filter]:
    filter_widget.js_on_change('value', callback)


# --- 5. LAYOUT AND SAVE ---
controls = column(course_filter, reason_filter, fees_filter, interest_filter, width=240)
charts_row_1 = row(p_donut_interest, p_bar_reasons, sizing_mode='scale_width')

main_layout = column(
    Div(text='<h2 style="margin:4px 0 8px 0;">Student Dropout Risk Dashboard</h2><div style="color:#666;">Use the interactive filters on the left to explore the data.</div>'),
    div_kpis,
    row(controls, charts_row_1),
    p_scatter,
    Div(text='<h3 style="margin:12px 0 6px 0;">Student Details</h3>'),
    data_table,
    sizing_mode='scale_width'
)

save(main_layout, filename='index.html', title='Student Dropout Risk Dashboard')
print("Final dashboard has been saved to 'student_dropout_dashboard_v7.html'")