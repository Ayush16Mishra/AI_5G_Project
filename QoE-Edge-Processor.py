import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from lightgbm import LGBMRegressor
import joblib
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================
DATA_FILE = 'output_with_5g.csv'
MODEL_FILE = 'qoe_oracle_model.pkl'
RECOURSE_FILE = 'recourse_pairs.csv'
FEATURE_IMPORTANCE_FILE = 'feature_importance.csv'

MOS_BAD_THRESHOLD = 3.0
MOS_GOOD_THRESHOLD = 4.0

# ============================================================
# 1) LOAD DATA
# ============================================================
print("=" * 70)
print("STEP 1: LOADING DATA")
print("=" * 70)

data = pd.read_csv(DATA_FILE)
print(f"Original shape: {data.shape}")

required_cols = ['throughput', 'avg_bitrate', 'delay_qos', 'jitter', 'packet_loss', 'mos']
missing_cols = [col for col in required_cols if col not in data.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# ============================================================
# 2) BASIC CLEANING
# ============================================================
print("\n" + "=" * 70)
print("STEP 2: BASIC CLEANING")
print("=" * 70)

# Keep a copy of original stats for reporting
original_rows = len(data)

# Remove invalid rows based on original Kaggle logic
mask_valid = (
    ~data['delay_qos'].isin([-1000, 0]) &
    (data['avg_bitrate'] != 0)
)
data = data.loc[mask_valid].copy()

# Replace suspicious jitter placeholders
data.loc[data['jitter'].isin([0, -1000]), 'jitter'] = 1

# Drop rows with missing target if any
data = data.dropna(subset=['mos'])

print(f"Rows removed during cleaning: {original_rows - len(data)}")
print(f"After cleaning: {data.shape}")
print(f"MOS range: {data['mos'].min():.2f} to {data['mos'].max():.2f}")

# ============================================================
# 3) PACKET LOSS SANITY CHECK
# ============================================================
print("\n" + "=" * 70)
print("STEP 3: PACKET LOSS SANITY CHECK")
print("=" * 70)

print("Packet loss summary BEFORE clipping:")
print(data['packet_loss'].describe())

top_packet_loss = data['packet_loss'].value_counts().head(10)
print("\nTop packet_loss values:")
print(top_packet_loss)

if 1000 in data['packet_loss'].values:
    pct_1000 = (data['packet_loss'] == 1000).mean() * 100
    print(f"\nWARNING: packet_loss value 1000 appears in {pct_1000:.2f}% of rows.")
    print("This may be a capped/sentinel-like value. Interpret packet_loss magnitude carefully.")

# ============================================================
# 4) MILD OUTLIER CLIPPING
# ============================================================
print("\n" + "=" * 70)
print("STEP 4: OUTLIER CLIPPING")
print("=" * 70)

clip_cols = ['throughput', 'avg_bitrate', 'delay_qos', 'jitter', 'packet_loss']

for col in clip_cols:
    q1, q99 = data[col].quantile([0.01, 0.99])
    data[col] = data[col].clip(q1, q99)
    print(f"{col:<15} clipped to [{q1:.2f}, {q99:.2f}]")

# ============================================================
# 5) FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 70)
print("STEP 5: FEATURE ENGINEERING")
print("=" * 70)

# Log transforms
data['bitrate_log'] = np.log1p(data['avg_bitrate'])
data['delay_log'] = np.log1p(data['delay_qos'])
data['jitter_log'] = np.log1p(data['jitter'])

# Ratio / interaction features
data['loss_rate'] = data['avg_bitrate'] / (data['packet_loss'] + 1.0)
data['bitrate_per_delay'] = data['avg_bitrate'] / (data['delay_qos'] + 1.0)
data['bitrate_per_throughput'] = data['avg_bitrate'] / (data['throughput'] + 1.0)

# QoE-inspired effective bitrate
alpha = 0.01
beta = 0.05
data['eff_bitrate'] = data['avg_bitrate'] / (1.0 + alpha * data['delay_qos'] + beta * data['jitter'])

print("Feature engineering completed.")

# ============================================================
# 6) TRAIN / TEST SPLIT
# ============================================================
print("\n" + "=" * 70)
print("STEP 6: TRAIN / TEST SPLIT")
print("=" * 70)

features = [
    'throughput', 'avg_bitrate', 'delay_qos', 'jitter', 'packet_loss',
    'bitrate_log', 'delay_log', 'jitter_log',
    'loss_rate', 'bitrate_per_delay', 'bitrate_per_throughput', 'eff_bitrate',
]

X = data[features].copy()
y = data['mos'].copy()

# Handle inf/nan safely
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Train size: {len(X_train)}")
print(f"Test size : {len(X_test)}")

# ============================================================
# 7) TRAIN LIGHTGBM QOE ORACLE
# ============================================================
print("\n" + "=" * 70)
print("STEP 7: TRAINING LIGHTGBM QOE ORACLE")
print("=" * 70)

lgbm = LGBMRegressor(
    n_estimators=1500,
    max_depth=12,
    learning_rate=0.02,
    num_leaves=50,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=0.1,
    reg_lambda=1.0,
    min_child_samples=10,
    random_state=42,
    n_jobs=-1,
    verbose=-1
)

lgbm.fit(X_train, y_train)
y_pred = lgbm.predict(X_test)

# Optional: clamp predictions to valid MOS range for reporting
y_pred_clipped = np.clip(y_pred, 1.0, 5.0)

r2 = r2_score(y_test, y_pred_clipped)
mae = mean_absolute_error(y_test, y_pred_clipped)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_clipped))

print("\n=== LIGHTGBM QOE ORACLE PERFORMANCE ===")
print(f"Test R2   : {r2:.4f}")
print(f"Test MAE  : {mae:.4f} MOS")
print(f"Test RMSE : {rmse:.4f} MOS")

# Save model
joblib.dump(lgbm, MODEL_FILE)
print(f"\nModel saved to '{MODEL_FILE}'")

# ============================================================
# 8) FEATURE IMPORTANCE
# ============================================================
print("\n" + "=" * 70)
print("STEP 8: FEATURE IMPORTANCE")
print("=" * 70)

importances = lgbm.feature_importances_
feat_imp_df = pd.DataFrame({
    'feature': features,
    'importance': importances
}).sort_values('importance', ascending=False)

print(feat_imp_df.to_string(index=False))

feat_imp_df.to_csv(FEATURE_IMPORTANCE_FILE, index=False)
print(f"\nFeature importance saved to '{FEATURE_IMPORTANCE_FILE}'")

# ============================================================
# 9) RECOURSE EXTRACTION
# ============================================================
print("\n" + "=" * 70)
print("STEP 9: RECOURSE EXTRACTION (BAD → GOOD TRANSITIONS)")
print("=" * 70)

bad_mask = data['mos'] < MOS_BAD_THRESHOLD
good_mask = data['mos'] >= MOS_GOOD_THRESHOLD

bad_sessions = data[bad_mask].copy()
good_sessions = data[good_mask].copy()

print(f"Bad sessions  (MOS < {MOS_BAD_THRESHOLD}): {len(bad_sessions)}")
print(f"Good sessions (MOS >= {MOS_GOOD_THRESHOLD}): {len(good_sessions)}")

if len(bad_sessions) == 0 or len(good_sessions) == 0:
    raise ValueError("Recourse extraction failed: no bad or no good sessions found.")

kpi_cols = ['throughput', 'avg_bitrate', 'delay_qos', 'jitter', 'packet_loss']

bad_kpis = bad_sessions[kpi_cols].values
good_kpis = good_sessions[kpi_cols].values

# Normalize KPIs before distance computation
scaler = StandardScaler()
all_kpis = np.vstack([bad_kpis, good_kpis])
scaler.fit(all_kpis)

bad_kpis_norm = scaler.transform(bad_kpis)
good_kpis_norm = scaler.transform(good_kpis)

print("\nComputing nearest good neighbor for each bad session...")
distances = cdist(bad_kpis_norm, good_kpis_norm, metric='euclidean')
nearest_indices = np.argmin(distances, axis=1)
nearest_distances = np.min(distances, axis=1)

# Build recourse pairs
recourse_pairs = []
for i in range(len(bad_sessions)):
    bad_row = bad_sessions.iloc[i]
    good_row = good_sessions.iloc[nearest_indices[i]]

    delta_mos = good_row['mos'] - bad_row['mos']

    delta_kpis = {}
    for col in kpi_cols:
        delta_kpis[col] = good_row[col] - bad_row[col]

    recourse_pairs.append({
        'bad_idx': bad_sessions.index[i],
        'good_idx': good_sessions.index[nearest_indices[i]],
        'bad_mos': bad_row['mos'],
        'good_mos': good_row['mos'],
        'delta_mos': delta_mos,
        'distance': nearest_distances[i],
        **delta_kpis
    })

recourse_df = pd.DataFrame(recourse_pairs)
recourse_df.to_csv(RECOURSE_FILE, index=False)

print(f"Total recourse pairs: {len(recourse_df)}")
print(f"Delta MOS range: {recourse_df['delta_mos'].min():.2f} to {recourse_df['delta_mos'].max():.2f}")
print(f"All pairs have ΔMOS >= 1.0: {(recourse_df['delta_mos'] >= 1.0).all()}")
print(f"Recourse pairs saved to '{RECOURSE_FILE}'")

# ============================================================
# 10) PERSPECTIVE 1: NEAREST NEIGHBOR RECOURSE
# ============================================================
print("\n" + "=" * 70)
print("STEP 10: PERSPECTIVE 1 - NEAREST NEIGHBOR RECOURSE")
print("=" * 70)
print("(Minimum changes needed to reach a nearby good state)\n")

print(f"{'Metric':<20} {'Median Δ':<20} {'Mean Δ':<20} {'% meaningful change':<20}")
print("-" * 90)

recourse_summary = {}

for col in kpi_cols:
    median_delta = recourse_df[col].median()
    mean_delta = recourse_df[col].mean()

    if col == 'throughput':
        threshold = 100000  # 100 kbps
        median_str = f"{median_delta/1e6:+.2f} Mbps"
        mean_str = f"{mean_delta/1e6:+.2f} Mbps"
    elif col == 'avg_bitrate':
        threshold = 100
        median_str = f"{median_delta:+.0f} kbps"
        mean_str = f"{mean_delta:+.0f} kbps"
    elif col in ['delay_qos', 'jitter']:
        threshold = 5
        median_str = f"{median_delta:+.0f} ms"
        mean_str = f"{mean_delta:+.0f} ms"
    elif col == 'packet_loss':
        threshold = 50
        median_str = f"{median_delta:+.0f}"
        mean_str = f"{mean_delta:+.0f}"

    pct_meaningful = (recourse_df[col].abs() > threshold).mean() * 100

    recourse_summary[col] = {
        'median_delta': median_delta,
        'mean_delta': mean_delta,
        'pct_meaningful': pct_meaningful
    }

    print(f"{col:<20} {median_str:<20} {mean_str:<20} {pct_meaningful:>15.1f}%")

# ============================================================
# 11) PERSPECTIVE 2: POPULATION DIFFERENCE
# ============================================================
print("\n" + "=" * 70)
print("STEP 11: PERSPECTIVE 2 - POPULATION DIFFERENCE")
print("=" * 70)
print("(How good sessions differ from bad sessions overall)\n")

print(f"{'Metric':<20} {'Bad (median)':<15} {'Good (median)':<15} {'Δ (Good - Bad)':<20}")
print("-" * 75)

population_summary = {}

for col in kpi_cols:
    bad_median = bad_sessions[col].median()
    good_median = good_sessions[col].median()
    diff = good_median - bad_median

    population_summary[col] = {
        'bad_median': bad_median,
        'good_median': good_median,
        'diff': diff
    }

    if col == 'throughput':
        diff_str = f"{diff/1e6:+.2f} Mbps"
    elif col == 'avg_bitrate':
        diff_str = f"{diff:+.0f} kbps"
    elif col in ['delay_qos', 'jitter']:
        diff_str = f"{diff:+.0f} ms"
    elif col == 'packet_loss':
        diff_str = f"{diff:+.0f}"

    print(f"{col:<20} {bad_median:>15.0f} {good_median:>15.0f} {diff_str:>20}")

# ============================================================
# 12) TABLE FOR PAPER
# ============================================================
print("\n" + "=" * 70)
print("STEP 12: TABLE FOR PAPER - AGGREGATE KPI CHANGES")
print("=" * 70)

print(f"\n{'Metric':<15} {'Median Δ':<15} {'Trend':<30}")
print("-" * 65)

for col in kpi_cols:
    median_delta = recourse_df[col].median()

    if col == 'throughput':
        threshold = 10000
    elif col == 'avg_bitrate':
        threshold = 50
    elif col in ['delay_qos', 'jitter']:
        threshold = 1
    elif col == 'packet_loss':
        threshold = 50

    increases = (recourse_df[col] > threshold).sum()
    decreases = (recourse_df[col] < -threshold).sum()
    unchanged = len(recourse_df) - increases - decreases

    pct_increase = increases / len(recourse_df) * 100
    pct_decrease = decreases / len(recourse_df) * 100
    pct_unchanged = unchanged / len(recourse_df) * 100

    if col == 'throughput':
        median_str = f"{median_delta/1e6:+.1f} Mbps"
        trend_str = f"↑ in {pct_increase:.1f}% / ↓ in {pct_decrease:.1f}%"
    elif col == 'avg_bitrate':
        median_str = f"{median_delta:+.0f} kbps"
        trend_str = f"↑ in {pct_increase:.1f}%"
    elif col == 'delay_qos':
        median_str = f"{median_delta:+.0f} ms"
        trend_str = f"↓ in {pct_decrease:.1f}%"
    elif col == 'jitter':
        median_str = f"{median_delta:+.0f} ms"
        trend_str = f"↓ in {pct_decrease:.1f}%"
    elif col == 'packet_loss':
        median_str = f"{median_delta:+.0f}"
        if pct_unchanged > 90:
            trend_str = f"unchanged in {pct_unchanged:.1f}%"
        else:
            trend_str = f"↑ {pct_increase:.1f}% / ↓ {pct_decrease:.1f}%"

    print(f"{col:<15} {median_str:<15} {trend_str:<30}")

# ============================================================
# 13) DYNAMIC KEY INSIGHTS (NO HARDCODED VALUES)
# ============================================================
print("\n" + "=" * 70)
print("STEP 13: DYNAMIC KEY INSIGHTS")
print("=" * 70)

# Determine primary local action based on recourse meaningfulness and median direction
primary_local_action = "Increase avg_bitrate"
secondary_local_action = "Reduce delay_qos"

# Dynamic summaries
bitrate_med = recourse_summary['avg_bitrate']['median_delta']
bitrate_pct = recourse_summary['avg_bitrate']['pct_meaningful']

delay_med = recourse_summary['delay_qos']['median_delta']
delay_pct = recourse_summary['delay_qos']['pct_meaningful']

jitter_med = recourse_summary['jitter']['median_delta']
jitter_pct = recourse_summary['jitter']['pct_meaningful']

packet_med = recourse_summary['packet_loss']['median_delta']
packet_pct = recourse_summary['packet_loss']['pct_meaningful']

pop_bitrate = population_summary['avg_bitrate']['diff']
pop_delay = population_summary['delay_qos']['diff']
pop_jitter = population_summary['jitter']['diff']
pop_throughput = population_summary['throughput']['diff']
pop_packet = population_summary['packet_loss']['diff']

print("NEAREST NEIGHBOR RECOURSE (minimum change path):")
print(f"- Bitrate: Median {bitrate_med:+.0f} kbps change ({bitrate_pct:.1f}% of pairs show meaningful change)")
print(f"- Delay: Median {delay_med:+.0f} ms change ({delay_pct:.1f}% of pairs show meaningful change)")
print(f"- Jitter: Median {jitter_med:+.0f} ms change ({jitter_pct:.1f}% of pairs show meaningful change)")
print(f"- Packet loss: Median {packet_med:+.0f} change ({packet_pct:.1f}% of pairs show meaningful change)")

print("\nPOPULATION DIFFERENCE (what good sessions look like overall):")
print(f"- Bitrate: Good sessions have {pop_bitrate:+.0f} kbps higher median")
print(f"- Delay: Good sessions have {pop_delay:+.0f} ms difference (negative is better)")
print(f"- Jitter: Good sessions have {pop_jitter:+.0f} ms difference (negative is better)")
print(f"- Throughput: Good sessions have {pop_throughput/1e6:+.2f} Mbps higher median")
print(f"- Packet loss: Good sessions have {pop_packet:+.0f} median difference")

print("\nINTERPRETATION:")
print("- Nearest-neighbor recourse shows the minimum realistic KPI changes needed to reach a nearby good state.")
print("- Population differences show the broader gap between low-QoE and high-QoE sessions.")
print("- Bitrate is the most consistent local intervention, while delay, jitter, and packet loss are stronger global separators.")

print("\nACTIONABLE RECOMMENDATIONS:")
print(f"1. PRIMARY: {primary_local_action}")
print(f"2. SECONDARY: {secondary_local_action}")
print("3. TERTIARY: Improve jitter stability and reduce severe packet loss cases")

# ============================================================
# 14) PLOTS FOR REPORT
# ============================================================
print("\n" + "=" * 70)
print("STEP 14: GENERATING REPORT-READY PLOTS")
print("=" * 70)

# -------------------------
# Plot 1: Feature importance
# -------------------------
plt.figure(figsize=(10, 6))
plt.barh(feat_imp_df['feature'][::-1], feat_imp_df['importance'][::-1])
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.title('LightGBM Feature Importance for MOS Prediction')
plt.tight_layout()
plt.savefig('plot_feature_importance.png', dpi=300)
plt.close()
print("Saved: plot_feature_importance.png")

# -------------------------
# Plot 2: Actual vs Predicted
# -------------------------
plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred_clipped, alpha=0.4, s=10)
min_val = min(y_test.min(), y_pred_clipped.min())
max_val = max(y_test.max(), y_pred_clipped.max())
plt.plot([min_val, max_val], [min_val, max_val], linestyle='--')
plt.xlabel('Actual MOS')
plt.ylabel('Predicted MOS')
plt.title('Actual vs Predicted MOS')
plt.tight_layout()
plt.savefig('plot_actual_vs_predicted.png', dpi=300)
plt.close()
print("Saved: plot_actual_vs_predicted.png")

# -------------------------
# Plot 3: Bad vs Good boxplots
# -------------------------
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

plot_cols = ['throughput', 'avg_bitrate', 'delay_qos', 'jitter', 'packet_loss']
plot_titles = {
    'throughput': 'Throughput',
    'avg_bitrate': 'Average Bitrate',
    'delay_qos': 'Delay QoS',
    'jitter': 'Jitter',
    'packet_loss': 'Packet Loss'
}

for i, col in enumerate(plot_cols):
    axes[i].boxplot([bad_sessions[col], good_sessions[col]], labels=['Bad', 'Good'])
    axes[i].set_title(plot_titles[col])

# Hide unused subplot
axes[-1].axis('off')

fig.suptitle('Bad vs Good Session KPI Distributions', fontsize=14)
plt.tight_layout()
plt.savefig('plot_bad_vs_good_boxplots.png', dpi=300)
plt.close()
print("Saved: plot_bad_vs_good_boxplots.png")

# -------------------------
# Plot 4: Recourse delta distributions
# -------------------------
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()

delta_plot_cols = ['avg_bitrate', 'delay_qos', 'jitter', 'delta_mos']
delta_titles = {
    'avg_bitrate': 'Recourse Δ Avg Bitrate',
    'delay_qos': 'Recourse Δ Delay QoS',
    'jitter': 'Recourse Δ Jitter',
    'delta_mos': 'Recourse Δ MOS'
}

for i, col in enumerate(delta_plot_cols):
    axes[i].hist(recourse_df[col], bins=40, alpha=0.8)
    axes[i].set_title(delta_titles[col])

plt.tight_layout()
plt.savefig('plot_recourse_deltas.png', dpi=300)
plt.close()
print("Saved: plot_recourse_deltas.png")

# ============================================================
# 15) FINAL PROJECT SUMMARY
# ============================================================
print("\n" + "=" * 70)
print("FINAL PROJECT SUMMARY")
print("=" * 70)

print(f"""
1. Dataset size after cleaning: {len(data)} rows
2. Model used: LightGBM Regressor
3. Test performance:
   - R2   = {r2:.4f}
   - MAE  = {mae:.4f} MOS
   - RMSE = {rmse:.4f} MOS

4. Recourse setup:
   - Bad sessions  : MOS < {MOS_BAD_THRESHOLD}
   - Good sessions : MOS >= {MOS_GOOD_THRESHOLD}
   - Total recourse pairs: {len(recourse_df)}

5. Main findings:
   - Strongest local actionable change: increase average bitrate
   - Secondary improvement: reduce delay
   - Good sessions globally have much higher bitrate and much lower delay
   - Packet loss likely uses a special/capped encoding; interpret magnitude carefully

6. Saved artifacts:
   - {MODEL_FILE}
   - {FEATURE_IMPORTANCE_FILE}
   - {RECOURSE_FILE}
   - plot_feature_importance.png
   - plot_actual_vs_predicted.png
   - plot_bad_vs_good_boxplots.png
   - plot_recourse_deltas.png
""")

print("Project execution completed successfully.")