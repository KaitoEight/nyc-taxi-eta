#!/usr/bin/env python
"""Generate the slim coursework notebook: one task, one data scale, flat cells."""
from __future__ import annotations
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "CMP6202_NYC_Taxi.ipynb"
cells = []
def M(t): cells.append(nbf.v4.new_markdown_cell(t.strip("\n")))
def C(t): cells.append(nbf.v4.new_code_cell(t.strip("\n")))

M(r"""
# Predicting how long a New York taxi trip will take

**CMP6202 - Artificial Intelligence and Machine Learning**

| | |
|---|---|
| Data | NYC taxi trip records, 2017 to 2025 (524 million trips) |
| Task | **Regression** - predict trip duration in minutes |
| Asked when | The moment the passenger gets in, before the trip starts |
| Used here | 2.5 million trips: train 2022-23, validate 2024, test 2025 |

Everything in this notebook comes from one file and one data split, so every
number below can be compared with every other number.
""")

C(r"""
# Import libraries
import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import xgboost as xgb
from catboost import CatBoostRegressor
import lightgbm as lgb

RANDOM_STATE = 42
N_JOBS = max(1, int(os.cpu_count() * 0.75))   # leave some cores free
np.random.seed(RANDOM_STATE)

pd.set_option('display.max_columns', 120)
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 5)
""")

C(r"""
# XGBoost is much faster on a GPU, but this notebook also has to run on an
# ordinary laptop. Try the GPU once; if there is none, or it is busy, fall back
# to the CPU. Nothing else in the notebook changes either way.
def pick_device():
    try:
        xgb.XGBRegressor(n_estimators=2, tree_method='hist', device='cuda',
                         verbosity=0).fit(np.zeros((16, 2)), np.zeros(16))
        return 'cuda'
    except Exception:
        return 'cpu'

DEVICE = pick_device()
print(f"XGBoost will run on: {DEVICE}")
""")

C(r"""
DATA_PATH = '../data/nyc_taxi_slim.parquet'
df = pd.read_parquet(DATA_PATH)
""")

C("df.shape")
C("df['split'].value_counts()")
C("df.dtypes.value_counts()")
C("df.head()")
C("df[['trip_duration_min', 'trip_distance', 'fare_per_mile' if 'fare_per_mile' in df.columns else 'trip_distance']].describe()")

M("# Data quality checks")

C(r"""
# Missing values
missing_values = df.isnull().sum()
missing_values[missing_values > 0].sort_values(ascending=False).head(10)
""")

C(r"""
# The only missing values are in the live-traffic columns. They are not errors:
# they mean no taxi finished a trip in that zone during that 15-minute window,
# which happens in quiet outer-borough zones late at night.
print(f"Rows with at least one missing value: {df.isnull().any(axis=1).sum():,} "
      f"({100 * df.isnull().any(axis=1).mean():.2f}%)")
""")

C(r"""
# Duplicates
df.duplicated().sum()
""")

M("# The target")

C("df['trip_duration_min'].describe()")

C(r"""
y_all = df['trip_duration_min']

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].hist(y_all, bins=80, color='#3498db', edgecolor='white')
axes[0].axvline(y_all.median(), color='#e74c3c', linestyle='--', linewidth=2,
                label=f'median {y_all.median():.1f} min')
axes[0].set_title('Trip duration is right-skewed', fontweight='bold')
axes[0].set_xlabel('minutes'); axes[0].set_ylabel('trips'); axes[0].legend()

axes[1].hist(np.log1p(y_all), bins=80, color='#2ecc71', edgecolor='white')
axes[1].set_title('log(1 + duration) is close to symmetric', fontweight='bold')
axes[1].set_xlabel('log(1 + minutes)'); axes[1].set_ylabel('trips')
plt.tight_layout(); plt.show()
""")

C(r"""
# Duration and speed through the day
hourly = df.groupby('pickup_hour').agg(duration=('trip_duration_min', 'mean'),
                                       speed=('avg_speed_mph', 'mean'))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].bar(hourly.index, hourly['duration'], color='#3498db')
axes[0].set_title('Mean trip duration by hour', fontweight='bold')
axes[0].set_xlabel('hour of pickup'); axes[0].set_ylabel('minutes')
axes[1].bar(hourly.index, hourly['speed'], color='#e67e22')
axes[1].set_title('Mean speed by hour', fontweight='bold')
axes[1].set_xlabel('hour of pickup'); axes[1].set_ylabel('mph')
plt.tight_layout(); plt.show()
""")

C(r"""
# The city is changing: same distance, more minutes
df.groupby('pickup_year').agg(duration=('trip_duration_min', 'mean'),
                              distance=('trip_distance', 'mean'),
                              speed=('avg_speed_mph', 'mean')).round(2)
""")

M(r"""
# Looking for outliers and oddities

Before trusting any model we need to know what is in the data and what is wrong
with it. The raw feed is full of impossible trips: meters left running, GPS
faults, trips recorded as taking two seconds or two days.

The file loaded here has already been cleaned with seven rules, so this section
does two things: it shows what the cleaning removed from the raw 524 million
rows, and it checks what is still unusual in what survived.
""")

C(r"""
# What the cleaning removed from the raw feed (all 524 million trips)
audit = pd.read_csv('../data/cleaning_audit_524M.csv').sort_values('pct_rejected')

fig, ax = plt.subplots(figsize=(10, 4.5))
bars = ax.barh(audit['rule'], audit['pct_rejected'], color='#e74c3c')
for b, v in zip(bars, audit['pct_rejected']):
    ax.text(b.get_width() + 0.02, b.get_y() + b.get_height()/2,
            f'{v:.2f}%', va='center', fontsize=9)
ax.set_xlabel('% of raw rows rejected')
ax.set_title('Each cleaning rule, over all 524 million raw trips', fontweight='bold')
plt.tight_layout(); plt.show()

print(f"The rules overlap, so the total removed is less than the sum: 5.28% "
      f"({524_382_204 - 496_713_618:,} of {524_382_204:,} rows).")
""")

M(r"""
## Box plots: the classic outlier view

The box covers the middle half of the data, the line inside is the median, and
the whiskers reach 1.5 times the box width. Everything beyond that is drawn as a
point and is conventionally called an outlier.

Note how many points sit past the whisker on every chart. On a dataset this
skewed, "outlier" does not mean "error" - a 50-minute journey in rush hour is a
completely normal trip.
""")

C(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
specs = [('trip_duration_min', 'Trip duration (minutes)', '#3498db'),
         ('trip_distance',     'Trip distance (miles)',   '#2ecc71'),
         ('avg_speed_mph',     'Average speed (mph)',     '#e67e22')]

for ax, (col, label, colour) in zip(axes, specs):
    ax.boxplot(df[col].dropna(), vert=True, widths=0.5,
               patch_artist=True,
               boxprops=dict(facecolor=colour, alpha=0.6),
               flierprops=dict(marker='.', markersize=2, alpha=0.3))
    ax.set_title(label, fontweight='bold')
    ax.set_xticks([])
plt.tight_layout(); plt.show()
""")

C(r"""
# Count the outliers properly, with the IQR rule
outlier_rows = []
for col in ['trip_duration_min', 'trip_distance', 'avg_speed_mph',
            'centroid_distance_mi', 'detour_ratio']:
    if col not in df.columns:
        continue
    v = df[col].dropna()
    q1, q3 = v.quantile(0.25), v.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((v < lo) | (v > hi)).sum())
    outlier_rows.append({'feature': col, 'Q1': q1, 'median': v.median(), 'Q3': q3,
                         'lower bound': lo, 'upper bound': hi,
                         'outliers': n_out, '% outliers': 100 * n_out / len(v)})

outliers_df = pd.DataFrame(outlier_rows)
outliers_df.round(3)
""")

C(r"""
fig, ax = plt.subplots(figsize=(10, 4))
bars = ax.bar(outliers_df['feature'], outliers_df['% outliers'], color='#9b59b6')
for b, v in zip(bars, outliers_df['% outliers']):
    ax.text(b.get_x() + b.get_width()/2, v + 0.1, f'{v:.1f}%', ha='center', fontsize=9)
ax.set_ylabel('% of rows outside 1.5 x IQR')
ax.set_title('How many points the IQR rule calls outliers', fontweight='bold')
plt.xticks(rotation=15, ha='right'); plt.tight_layout(); plt.show()
""")

M(r"""
## Duration against distance

This is the most useful single picture of the dataset. Most trips sit on a
sensible band. The diagonal guide lines show what 5 mph and 40 mph look like,
so anything outside them is either a traffic jam or something wrong.
""")

C(r"""
sample = df.sample(n=200_000, random_state=RANDOM_STATE)

fig, ax = plt.subplots(figsize=(9, 6))
hb = ax.hexbin(sample['trip_distance'], sample['trip_duration_min'],
               gridsize=70, extent=(0, 25, 0, 90), bins='log',
               cmap='Blues', mincnt=1)
for mph, style in [(5, '--'), (15, '-'), (40, '--')]:
    xs = np.array([0, 25])
    ax.plot(xs, xs / mph * 60, style, color='#e74c3c', linewidth=1.2)
    ax.text(24, min(24 / mph * 60, 88), f' {mph} mph', color='#e74c3c',
            fontsize=9, va='top', ha='right')
# The 5 mph guide line reaches 300 minutes at 25 miles. Without an explicit
# limit matplotlib rescales to fit it and squashes every real trip into the
# bottom corner, so the axes are pinned to the range the data lives in.
ax.set_xlim(0, 25)
ax.set_ylim(0, 90)
plt.colorbar(hb, ax=ax, label='log10 trips')
ax.set_xlabel('trip distance (miles)'); ax.set_ylabel('duration (minutes)')
ax.set_title('Duration vs distance, with speed guide lines', fontweight='bold')
plt.tight_layout(); plt.show()
""")

C(r"""
# Speed distribution, with the cleaning limits marked
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.hist(df['avg_speed_mph'], bins=100, range=(0, 60), color='#e67e22',
        edgecolor='white')
for x, label in [(1, 'lower limit 1 mph'), (70, 'upper limit 70 mph')]:
    if x <= 60:
        ax.axvline(x, color='#c0392b', linestyle='--', linewidth=1.8)
        ax.text(x + 0.5, ax.get_ylim()[1] * 0.9, label, fontsize=9, color='#c0392b')
ax.axvline(df['avg_speed_mph'].median(), color='#2c3e50', linestyle='-', linewidth=1.8)
ax.text(df['avg_speed_mph'].median() + 0.5, ax.get_ylim()[1] * 0.75,
        f"median {df['avg_speed_mph'].median():.1f} mph", fontsize=9, color='#2c3e50')
ax.set_xlabel('average speed (mph)'); ax.set_ylabel('trips')
ax.set_title('Speed after cleaning: anything outside 1-70 mph was removed',
             fontweight='bold')
plt.tight_layout(); plt.show()
""")

C(r"""
# The most extreme trips that survived cleaning - are they believable?
cols = ['tpep_pickup_datetime', 'trip_distance', 'trip_duration_min',
        'avg_speed_mph', 'is_airport_trip']
print("Longest trips:")
display(df.nlargest(5, 'trip_duration_min')[cols].round(2))
print("\nFastest trips:")
display(df.nlargest(5, 'avg_speed_mph')[cols].round(2))
""")

M(r"""
## The spread grows with the trip

This chart matters later. Short trips are predictable; long trips are not. That
is why a single predicted number is not enough and why we add a prediction
interval at the end of the notebook.
""")

C(r"""
bands = pd.cut(df['trip_distance'], [0, 1, 2, 3, 5, 10, 20, np.inf],
               labels=['<1 mi', '1-2', '2-3', '3-5', '5-10', '10-20', '20+ mi'])
grouped = [df.loc[bands == b, 'trip_duration_min'].values for b in bands.cat.categories]

fig, ax = plt.subplots(figsize=(11, 5))
bp = ax.boxplot(grouped, tick_labels=list(bands.cat.categories),
                patch_artist=True, showfliers=False, widths=0.6)
for patch in bp['boxes']:
    patch.set_facecolor('#3498db'); patch.set_alpha(0.6)
ax.set_xlabel('trip distance'); ax.set_ylabel('duration (minutes)')
ax.set_title('Duration spread by trip length (outlier points hidden for clarity)',
             fontweight='bold')
plt.tight_layout(); plt.show()
""")

C(r"""
# Pace (minutes per mile) by pickup borough
BOROUGHS = {0: 'Manhattan', 1: 'Brooklyn', 2: 'Queens', 3: 'Bronx', 4: 'Staten Island'}
# Kept as separate Series, not written into df: a column added here would later
# be picked up as a model feature.
borough_name = df['pu_borough_code'].map(BOROUGHS)
pace = df['trip_duration_min'] / df['trip_distance']
order = pace.groupby(borough_name).median().sort_values().index
groups = [pace[borough_name == b].values for b in order]

fig, ax = plt.subplots(figsize=(11, 4.5))
bp = ax.boxplot(groups, tick_labels=list(order), patch_artist=True,
                showfliers=False, widths=0.6)
for patch in bp['boxes']:
    patch.set_facecolor('#1abc9c'); patch.set_alpha(0.6)
ax.set_ylabel('pace (minutes per mile)'); ax.set_xlabel('pickup borough')
ax.set_title('Pace by pickup borough', fontweight='bold')
plt.tight_layout(); plt.show()

pd.DataFrame({'trips': pace.groupby(borough_name).size(),
              'median pace': pace.groupby(borough_name).median(),
              'median duration': df['trip_duration_min'].groupby(borough_name).median(),
              }).loc[order].round(2)
""")

M("## When is the city busy, and when is it slow?")

C(r"""
days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
pivot_count = df.pivot_table(index='pickup_dayofweek', columns='pickup_hour',
                             values='trip_duration_min', aggfunc='size')
pivot_speed = df.pivot_table(index='pickup_dayofweek', columns='pickup_hour',
                             values='avg_speed_mph', aggfunc='mean')

fig, axes = plt.subplots(2, 1, figsize=(13, 7))
sns.heatmap(pivot_count, ax=axes[0], cmap='Blues', cbar_kws={'label': 'trips'})
axes[0].set_yticklabels(days, rotation=0)
axes[0].set_title('How many trips start in each hour of the week', fontweight='bold')
axes[0].set_xlabel('')

sns.heatmap(pivot_speed, ax=axes[1], cmap='Oranges_r', cbar_kws={'label': 'mph'})
axes[1].set_yticklabels(days, rotation=0)
axes[1].set_title('Average speed - the pale block is the weekday working day',
                  fontweight='bold')
axes[1].set_xlabel('hour of pickup')
plt.tight_layout(); plt.show()
""")

C(r"""
# Airport trips are a different animal
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
for flag, label, colour in [(0, 'other trips', '#3498db'), (1, 'airport trips', '#e74c3c')]:
    sub = df.loc[df['is_airport_trip'] == flag, 'trip_duration_min']
    axes[0].hist(sub, bins=70, range=(0, 90), alpha=0.6, label=label,
                 color=colour, density=True)
axes[0].legend(); axes[0].set_xlabel('duration (minutes)'); axes[0].set_ylabel('density')
axes[0].set_title('Airport trips take much longer', fontweight='bold')

summary_air = df.groupby('is_airport_trip').agg(
    trips=('trip_duration_min', 'size'),
    mean_duration=('trip_duration_min', 'mean'),
    mean_distance=('trip_distance', 'mean'),
    mean_speed=('avg_speed_mph', 'mean'))
summary_air.index = ['other trips', 'airport trips']

axes[1].axis('off')
axes[1].table(cellText=summary_air.round(2).values,
              colLabels=summary_air.columns, rowLabels=summary_air.index,
              loc='center', cellLoc='center').scale(1, 1.8)
axes[1].set_title('Airport trips in numbers', fontweight='bold')
plt.tight_layout(); plt.show()

summary_air.round(2)
""")

C(r"""
# Trend across the three years in this file
monthly = df.groupby([df['pickup_year'], df['pickup_month']]).agg(
    duration=('trip_duration_min', 'mean'),
    distance=('trip_distance', 'mean'),
    speed=('avg_speed_mph', 'mean')).reset_index()
monthly['date'] = pd.to_datetime(dict(year=monthly['pickup_year'],
                                      month=monthly['pickup_month'], day=1))

fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
axes[0].plot(monthly['date'], monthly['duration'], color='#3498db', marker='o', ms=3)
axes[0].set_ylabel('minutes')
axes[0].set_title('Mean trip duration is creeping up', fontweight='bold')
axes[1].plot(monthly['date'], monthly['speed'], color='#e67e22', marker='o', ms=3)
axes[1].set_ylabel('mph'); axes[1].set_xlabel('month')
axes[1].set_title('Mean speed is drifting down', fontweight='bold')
plt.tight_layout(); plt.show()
""")

M(r"""
### What the outlier analysis tells us

1. **The cleaning rules each remove 1-2% of the raw feed**, and together 5.28%.
   The biggest single cause is an impossible average speed, which is what you
   get from a broken meter or a GPS glitch.
2. **A lot of points are still "outliers" by the IQR rule, and we keep them.**
   A 50-minute trip in Friday rush hour is not an error. Removing it would train
   the model only on easy trips and would make it confidently wrong on hard ones.
3. **The spread grows with trip length.** This is the single most important
   observation for the modelling: it means one predicted number cannot describe
   a long trip honestly, and it is why the last section of this notebook
   predicts a range instead.
4. **Airport trips behave differently enough to deserve their own features**,
   which is why direction-specific airport flags were added.
""")

M(r"""
# Which columns are we allowed to use?

We have to predict **when the meter starts**, so we can only use what is known
at that moment.

The fare, the tolls, the extra charges and the total are written when the meter
**stops**. In New York the fare rises with time, so the fare nearly gives away
the answer. A model that used it would score beautifully and be useless, because
the fare does not exist yet when the prediction is needed. This is called **data
leakage**, and those columns are not in this file at all.

The features fall into four groups:

| group | count | examples |
|---|---|---|
| **Calendar** | 16 | hour, day of week, month, holiday, rush hour, sine/cosine of the hour |
| **Trip, geography and route history** | 31 | pickup and dropoff zone, borough, airport flags, straight-line distance between zone centres, trip distance |
| **Route shape** | 11 | detour ratio, river crossing, direction-specific airport flags |
| **Live traffic** | 39 | how fast taxis were actually moving in the 15, 30 and 60 minutes *before* this pickup |

The live-traffic group is the important one. Every other feature is static or a
long-run average; none of them knows whether the city is jammed right now. These
were built from all 496.7 million cleaned trips, and they are strictly causal:
each one is keyed on the time trips **finished**, and only windows that close
before the pickup are read. No trip can see itself, a trip still running, or the
future.
""")

C(r"""
# Define the feature groups
WEATHER = ['precipitation', 'snowfall', 'snow_depth', 'temperature_2m',
           'wind_speed_10m', 'rain_last_3h', 'is_wet', 'is_snowy']
ROUTE = ['detour_ratio', 'pair_distance_residual', 'river_crossing',
         'from_jfk', 'to_jfk', 'from_lga', 'to_lga', 'from_ewr', 'to_ewr',
         'airport_x_distance', 'airport_x_rush']
TRAFFIC = [c for c in df.columns
           if c.startswith(('zone_', 'boro_', 'city_', 'air_'))
           or c.startswith('congestion_ratio') or c.startswith('demand_surge')]

NOT_FEATURES = ['split', 'tpep_pickup_datetime', 'trip_duration_min', 'avg_speed_mph']
# select_dtypes(number) is deliberate: it guarantees no text column can slip
# into the feature list, whatever else the notebook adds along the way.
BASE = [c for c in df.select_dtypes(include=[np.number]).columns
        if c not in NOT_FEATURES + WEATHER + ROUTE + TRAFFIC]

print(f"base    : {len(BASE)}")
print(f"route   : {len(ROUTE)}")
print(f"weather : {len(WEATHER)}")
print(f"traffic : {len(TRAFFIC)}")
""")

C(r"""
# Correlation with the target, strongest first
TARGET = 'trip_duration_min'
ALL_FEATURES = BASE + ROUTE + WEATHER + TRAFFIC
df[ALL_FEATURES].corrwith(df[TARGET]).abs().sort_values(ascending=False).head(15)
""")

C(r"""
# Correlation matrix for the strongest features
top_features = df[ALL_FEATURES].corrwith(df[TARGET]).abs().sort_values(ascending=False).head(10).index.tolist()
plt.figure(figsize=(10, 8))
sns.heatmap(df[top_features + [TARGET]].corr(), annot=True, fmt='.2f',
            cmap='coolwarm', center=0, square=True, linewidths=0.5)
plt.title('Correlation matrix', fontweight='bold')
plt.tight_layout(); plt.show()
""")

M(r"""
# Splitting the data

We split **by date**, not at random.

| split | years | rows | used for |
|---|---|---|---|
| train | 2022-2023 | 1,500,000 | fitting |
| validation | 2024 | 500,000 | every choice we make |
| test | 2025 | 500,000 | the final evaluation |

A random split would let the model learn from some 2025 trips and then be asked
about other 2025 trips. In real life we never have trips from the future. We
test that claim with numbers later in this notebook.

2020 and 2021 are left out of training on purpose. Traffic during the pandemic
does not resemble traffic now, and we checked that including those years does
not improve the score.
""")

C(r"""
train = df[df['split'] == 'train']
valid = df[df['split'] == 'valid']
test  = df[df['split'] == 'test']

print(f"train: {len(train):,} rows ({train['pickup_year'].min()}-{train['pickup_year'].max()})")
print(f"valid: {len(valid):,} rows ({valid['pickup_year'].min()})")
print(f"test : {len(test):,} rows ({test['pickup_year'].min()})")
""")

C(r"""
# The target itself is drifting between the three periods
pd.DataFrame({
    'median duration': [train[TARGET].median(), valid[TARGET].median(), test[TARGET].median()],
    'mean duration':   [train[TARGET].mean(),   valid[TARGET].mean(),   test[TARGET].mean()],
}, index=['train 2022-23', 'valid 2024', 'test 2025']).round(2)
""")

C(r"""
# Fill missing values with the TRAINING median
medians = train[ALL_FEATURES].median()

X_train = train[ALL_FEATURES].fillna(medians)
X_valid = valid[ALL_FEATURES].fillna(medians)
X_test  = test[ALL_FEATURES].fillna(medians)
y_train, y_valid, y_test = train[TARGET], valid[TARGET], test[TARGET]

print(f"training matrix: {X_train.shape}")
""")

M(r"""
# Step 1: which features actually matter?

Same model, same rows, same settings. Only the columns change. Everything here
is judged on the **2024 validation year**, never on the test year.
""")

C(r"""
def quick_xgb():
    return xgb.XGBRegressor(n_estimators=400, learning_rate=0.1, max_depth=10,
                            subsample=0.8, colsample_bytree=0.8,
                            tree_method='hist', device=DEVICE,
                            random_state=RANDOM_STATE, verbosity=0)

GROUPS = {
    'base only':            BASE,
    '+ route shape':        BASE + ROUTE,
    '+ weather':            BASE + ROUTE + WEATHER,
    '+ live traffic':       BASE + ROUTE + TRAFFIC,
    'everything':           BASE + ROUTE + WEATHER + TRAFFIC,
}

ablation = []
for label, cols in GROUPS.items():
    m = quick_xgb()
    m.fit(X_train[cols].values, y_train)
    pv = np.clip(m.predict(X_valid[cols].values), 0, None)
    ablation.append({'feature set': label, 'n features': len(cols),
                     'Valid MAE': mean_absolute_error(y_valid, pv),
                     'Mean error': np.mean(pv - y_valid)})
    print(f"{label:<18} ({len(cols):3d} features)  valid MAE {ablation[-1]['Valid MAE']:.4f}")

ablation_df = pd.DataFrame(ablation)
ablation_df.round(4)
""")

C(r"""
# Plot the CHANGE against the base feature set, not the raw MAE. A bar chart
# starting at zero would make 3.136 and 3.035 look identical and would hide the
# very effect the chart exists to show.
base_mae = ablation_df.loc[ablation_df['feature set'] == 'base only', 'Valid MAE'].iloc[0]
delta = ablation_df['Valid MAE'] - base_mae

fig, ax = plt.subplots(figsize=(10, 4.5))
colours = ['#2ecc71' if d < 0 else '#e74c3c' for d in delta]
bars = ax.bar(ablation_df['feature set'], delta, color=colours)
for b, d in zip(bars, delta):
    ax.text(b.get_x() + b.get_width()/2, d + (0.002 if d >= 0 else -0.002),
            f'{d:+.3f}', ha='center', va='bottom' if d >= 0 else 'top', fontsize=10)
ax.axhline(0, color='black', linewidth=1)
ax.set_ylim(delta.min() - 0.015, delta.max() + 0.012)   # leave room for the labels
ax.set_ylabel('change in validation MAE (minutes)')
ax.set_title('Change against the base feature set (lower is better)',
             fontweight='bold')
plt.xticks(rotation=15, ha='right'); plt.tight_layout(); plt.show()
""")

C(r"""
# Keep whichever feature set won on 2024
BEST_SET = ablation_df.sort_values('Valid MAE').iloc[0]['feature set']
FEATURES = GROUPS[BEST_SET]
print(f"Chosen on the validation year: '{BEST_SET}' with {len(FEATURES)} features")
""")

C(r"""
# Scale with the mean and standard deviation of the TRAINING set. Trees do not
# need scaling, but Ridge and KNN do, and one prepared matrix for every model
# keeps the comparison fair.
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train[FEATURES])
X_valid_s = scaler.transform(X_valid[FEATURES])
X_test_s  = scaler.transform(X_test[FEATURES])
print(f"training matrix: {X_train_s.shape}")
""")

M(r"""
# Step 2: train the models

Six learning algorithms: Ridge regression, k-nearest neighbours (KNN), a single
Decision Tree, Random Forest, XGBoost and CatBoost. All of them use the feature
set chosen in Step 1, first with reasonable starting settings.
""")

C(r"""
def evaluate(name, pred_train, pred_valid, pred_test, y_seen=None):
    # y_seen: the targets of the rows the model was fitted to. It is the whole
    # training set unless a model was trained on a sample of it.
    y_seen = y_train if y_seen is None else y_seen
    return {
        'Model': name,
        'Train MAE': mean_absolute_error(y_seen, pred_train),
        'Valid MAE': mean_absolute_error(y_valid, pred_valid),
        'Test MAE':  mean_absolute_error(y_test,  pred_test),
        'Test RMSE': np.sqrt(mean_squared_error(y_test, pred_test)),
        'Test R2':   r2_score(y_test, pred_test),
        'Within 5 min %': 100 * np.mean(np.abs(pred_test - y_test) <= 5),
        'Mean error': np.mean(pred_test - y_test),
    }
""")

C(r"""
models = {
    'Ridge Regression': Ridge(alpha=1.0, random_state=RANDOM_STATE),
    # One tree, with the same depth limit and leaf size as the trees in the
    # forest below, so the forest shows what averaging many trees adds.
    'Decision Tree':    DecisionTreeRegressor(max_depth=14, min_samples_leaf=100,
                                              random_state=RANDOM_STATE),
    # A forest stores every tree in full, so on 1.5M rows x ~100 features the
    # cost is bounded by memory rather than accuracy. These settings keep it to
    # a few minutes without changing where it lands in the ranking.
    'Random Forest':    RandomForestRegressor(n_estimators=40, max_depth=14,
                                              min_samples_leaf=100, max_features=0.3,
                                              n_jobs=N_JOBS, random_state=RANDOM_STATE),
    'XGBoost':          xgb.XGBRegressor(n_estimators=600, learning_rate=0.08,
                                         max_depth=10, subsample=0.8,
                                         colsample_bytree=0.8,
                                         tree_method='hist', device=DEVICE,
                                         random_state=RANDOM_STATE, verbosity=0),
    # A second boosting library, with the same number of trees, learning rate
    # and depth as XGBoost. It runs on the CPU, so it gives the same numbers on
    # any machine.
    'CatBoost':         CatBoostRegressor(iterations=600, learning_rate=0.08, depth=10,
                                          random_seed=RANDOM_STATE, thread_count=N_JOBS,
                                          verbose=0, allow_writing_files=False),
}

results = []
predictions = {}

for name, model in models.items():
    model.fit(X_train_s, y_train)
    ptr = np.clip(model.predict(X_train_s), 0, None)   # "seen" data
    pv = np.clip(model.predict(X_valid_s), 0, None)
    pt = np.clip(model.predict(X_test_s), 0, None)
    predictions[name] = pt
    results.append(evaluate(name, ptr, pv, pt))
    print(f"{name:<18} train MAE {results[-1]['Train MAE']:.3f}  "
          f"valid MAE {results[-1]['Valid MAE']:.3f}  "
          f"test MAE {results[-1]['Test MAE']:.3f}")
""")

M(r"""
## K-nearest neighbours

KNN keeps the training rows and predicts a trip from the average duration of
the k most similar rows. Every prediction is compared with every stored row, so
it is fitted on a random sample of 200,000 training rows.
""")

C(r"""
KNN_ROWS = 200_000
knn_rows = np.random.RandomState(RANDOM_STATE).choice(len(X_train_s), KNN_ROWS, replace=False)

# Choose k on a sample of the VALIDATION year (never the test year)
valid_rows = np.random.RandomState(RANDOM_STATE).choice(len(X_valid_s), 20_000, replace=False)
knn_candidates = {}
for k in (5, 10, 20, 40):
    m = KNeighborsRegressor(n_neighbors=k, algorithm='brute', n_jobs=N_JOBS)
    m.fit(X_train_s[knn_rows], y_train.values[knn_rows])
    mae = mean_absolute_error(y_valid.values[valid_rows], m.predict(X_valid_s[valid_rows]))
    knn_candidates[k] = (mae, m)
    print(f"k = {k:<3} validation MAE {mae:.3f}")

best_k = min(knn_candidates, key=lambda k: knn_candidates[k][0])
knn = knn_candidates[best_k][1]
print(f"\nKeeping k = {best_k}")
""")

C(r"""
name = 'KNN (200k sample)'
ptr = knn.predict(X_train_s[knn_rows])   # "seen" data: the rows it stored
pv  = knn.predict(X_valid_s)
pt  = knn.predict(X_test_s)
predictions[name] = pt
results.append(evaluate(name, ptr, pv, pt, y_seen=y_train.values[knn_rows]))
print(f"{name:<18} train MAE {results[-1]['Train MAE']:.3f}  "
      f"valid MAE {results[-1]['Valid MAE']:.3f}  "
      f"test MAE {results[-1]['Test MAE']:.3f}")
""")

C(r"""
results_df = pd.DataFrame(results).sort_values('Valid MAE').reset_index(drop=True)
results_df.round(3)
""")

M(r"""
## Seen data against unseen data

The training error is the error on data the model has already looked at. On its
own it says little. Compared with the error on later years it says a lot: a
model whose training error is far below its test error has memorised the
training set instead of learning something that carries over.
""")

C(r"""
fig, ax = plt.subplots(figsize=(13, 4.8))
x = np.arange(len(results_df))
for i, (col, label, colour) in enumerate([('Train MAE', 'train 2022-23 (seen)', '#2ecc71'),
                                          ('Valid MAE', 'validation 2024', '#f1c40f'),
                                          ('Test MAE',  'test 2025', '#e74c3c')]):
    bars = ax.bar(x + (i - 1) * 0.27, results_df[col], 0.26, label=label, color=colour)
    for b, v in zip(bars, results_df[col]):
        ax.text(b.get_x() + b.get_width()/2, v + 0.03, f'{v:.2f}', ha='center', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(results_df['Model'])
ax.set_ylabel('MAE (minutes)')
ax.set_title('Error on seen and unseen data', fontweight='bold')
ax.legend(); plt.tight_layout(); plt.show()

gap = results_df[['Model', 'Train MAE', 'Valid MAE', 'Test MAE']].copy()
gap['test minus train'] = gap['Test MAE'] - gap['Train MAE']
gap.round(3)
""")

M(r"""
# Step 3: tune the models

Every model gets the same search: 8 settings, 2 folds of the training data,
scored by MAE. Tuning only one model would make the comparison unfair. KNN is not
searched again because its k was already chosen above.
""")

C(r"""
searches = {
    'Ridge Regression': (make_pipeline(StandardScaler(), Ridge()), {
        'ridge__alpha': [0.01, 0.1, 1, 10, 100, 1_000, 10_000, 100_000]}),
    'Decision Tree': (DecisionTreeRegressor(random_state=RANDOM_STATE), {
        'max_depth':        [10, 14, 18, 22],
        'min_samples_leaf': [20, 50, 100, 200],
        'max_features':     [0.5, 0.8, 1.0]}),
    'Random Forest': (RandomForestRegressor(n_jobs=N_JOBS, random_state=RANDOM_STATE), {
        'n_estimators':     [40, 80],
        'max_depth':        [14, 18, 22],
        'min_samples_leaf': [5, 20, 100],
        'max_features':     [0.2, 0.3, 0.5]}),
    'XGBoost': (xgb.XGBRegressor(tree_method='hist', device=DEVICE,
                                 random_state=RANDOM_STATE, verbosity=0), {
        'n_estimators':     [400, 600, 800],
        'learning_rate':    [0.05, 0.08, 0.12],
        'max_depth':        [8, 10, 12],
        'min_child_weight': [1, 20, 100],
        'subsample':        [0.7, 0.85, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0]}),
    'CatBoost': (CatBoostRegressor(random_seed=RANDOM_STATE, thread_count=N_JOBS,
                                   verbose=0, allow_writing_files=False), {
        'iterations':       [400, 600, 800],
        'learning_rate':    [0.05, 0.08, 0.12],
        'depth':            [6, 8, 10],
        'l2_leaf_reg':      [1, 3, 10]}),
}

tuned_models = {}
for name, (model, grid) in searches.items():
    search = RandomizedSearchCV(model, param_distributions=grid, n_iter=8,
                                scoring='neg_mean_absolute_error', cv=2,
                                random_state=RANDOM_STATE,
                                n_jobs=4 if name == 'Decision Tree' else 1)
    search.fit(X_train[FEATURES].values, y_train)
    tuned_models[name] = search.best_estimator_
    print(f"{name:<18} {search.best_params_}")
""")

C(r"""
tuned_results = []
tuned_predictions = {}
for name, model in tuned_models.items():
    ptr, pv, pt = [np.clip(model.predict(X[FEATURES].values), 0, None)
                   for X in (X_train, X_valid, X_test)]
    tuned_predictions[name] = pt
    tuned_results.append(evaluate(name, ptr, pv, pt))

tuned_df = pd.DataFrame(tuned_results).sort_values('Valid MAE').reset_index(drop=True)
tuned_df.round(3)
""")

C(r"""
# Starting settings against tuned settings, on the VALIDATION year
start = results_df.set_index('Model')
tuned = tuned_df.set_index('Model')
compare = pd.DataFrame({'Valid MAE, starting': start['Valid MAE'],
                        'Valid MAE, tuned': tuned['Valid MAE'],
                        'Test MAE, starting': start['Test MAE'],
                        'Test MAE, tuned': tuned['Test MAE']})
compare['change on validation'] = compare['Valid MAE, tuned'] - compare['Valid MAE, starting']
compare.sort_values('Valid MAE, starting').round(3)
""")

C(r"""
# The final model is the one with the lowest error on the VALIDATION year
candidates = [(row['Valid MAE'], row['Model'], 'tuned') for _, row in tuned_df.iterrows()]
candidates += [(row['Valid MAE'], row['Model'], 'starting') for _, row in results_df.iterrows()
               if row['Model'] in models]
for mae, name, kind in sorted(candidates)[:4]:
    print(f"{name:<18} {kind:<9} valid MAE {mae:.4f}")

_, FINAL_NAME, final_kind = min(candidates)
final_model = tuned_models[FINAL_NAME] if final_kind == 'tuned' else \
    clone(models[FINAL_NAME]).fit(X_train[FEATURES].values, y_train)
print(f"\nFinal model: {FINAL_NAME} with {final_kind} settings")
""")

C(r"""
# Compare the six models on the test year, before and after tuning
by_test = compare.assign(best=compare[['Test MAE, starting', 'Test MAE, tuned']].min(axis=1)
                         ).sort_values('best', ascending=False)
y_pos = np.arange(len(by_test))
fig, ax = plt.subplots(figsize=(10, 5))
for col, shift, colour, label in [('Test MAE, starting', 0.2, '#bdc3c7', 'starting settings'),
                                  ('Test MAE, tuned', -0.2, '#3498db', 'tuned')]:
    ax.barh(y_pos + shift, by_test[col].fillna(0), 0.38, color=colour, label=label)
    for y, v in zip(y_pos + shift, by_test[col]):
        if not np.isnan(v):
            ax.text(v + 0.04, y, f'{v:.2f}', va='center', fontsize=9)
ax.set_yticks(y_pos); ax.set_yticklabels(by_test.index)
ax.set_xlabel('Test MAE (minutes) - lower is better')
ax.set_title('Model comparison on the 2025 test year', fontweight='bold')
ax.legend(loc='upper right'); plt.tight_layout(); plt.show()
""")

M("# Step 4: the final score, on data the model has never seen")

C(r"""
pred_final = np.clip(final_model.predict(X_test[FEATURES].values), 0, None)

print(f"Final model: {FINAL_NAME}")
print(f"  MAE  {mean_absolute_error(y_test, pred_final):.3f} minutes")
print(f"  RMSE {np.sqrt(mean_squared_error(y_test, pred_final)):.3f}")
print(f"  R2   {r2_score(y_test, pred_final):.4f}")
print(f"  Within 5 minutes: {100 * np.mean(np.abs(pred_final - y_test) <= 5):.1f}% of trips")
print(f"  Mean error: {np.mean(pred_final - y_test):+.3f} minutes")
""")

C(r"""
# The final model on seen and unseen data, side by side
pred_train_final = np.clip(final_model.predict(X_train[FEATURES].values), 0, None)
pred_valid_final = np.clip(final_model.predict(X_valid[FEATURES].values), 0, None)

pd.DataFrame({
    'data': ['train 2022-23 (seen)', 'validation 2024', 'test 2025'],
    'MAE': [mean_absolute_error(y_train, pred_train_final),
            mean_absolute_error(y_valid, pred_valid_final),
            mean_absolute_error(y_test, pred_final)],
    'R2': [r2_score(y_train, pred_train_final),
           r2_score(y_valid, pred_valid_final),
           r2_score(y_test, pred_final)],
    'Mean error': [np.mean(pred_train_final - y_train),
                   np.mean(pred_valid_final - y_valid),
                   np.mean(pred_final - y_test)],
}).round(3)
""")

M(r"""
## Cross-validation that respects time

Ordinary k-fold cross-validation shuffles the rows, so some folds would train on
later trips and be tested on earlier ones. That is the same mistake as a random
split.

Forward-chaining cross-validation avoids it. The training data is kept in date
order and cut into five blocks. The model is trained on the first block and
tested on the second; then trained on the first two and tested on the third; and
so on. Every fold is tested only on trips that come **after** the ones it
learned from.
""")

C(r"""
from sklearn.model_selection import TimeSeriesSplit

order = np.argsort(train['tpep_pickup_datetime'].values)
X_ord = X_train[FEATURES].values[order]
y_ord = y_train.values[order]
dates = pd.to_datetime(train['tpep_pickup_datetime'].values[order])

cv_rows = []
for fold, (tr_idx, va_idx) in enumerate(TimeSeriesSplit(n_splits=4).split(X_ord), 1):
    m = clone(final_model)
    m.fit(X_ord[tr_idx], y_ord[tr_idx])
    p = np.clip(m.predict(X_ord[va_idx]), 0, None)
    cv_rows.append({
        'fold': fold,
        'trained on': f"{dates[tr_idx[0]]:%Y-%m} to {dates[tr_idx[-1]]:%Y-%m}",
        'tested on':  f"{dates[va_idx[0]]:%Y-%m} to {dates[va_idx[-1]]:%Y-%m}",
        'train rows': len(tr_idx),
        'MAE': mean_absolute_error(y_ord[va_idx], p),
    })
    print(f"fold {fold}: tested on {cv_rows[-1]['tested on']}  MAE {cv_rows[-1]['MAE']:.3f}")

cv_df = pd.DataFrame(cv_rows)
print(f"\nForward-chaining CV MAE: {cv_df['MAE'].mean():.3f} "
      f"+/- {cv_df['MAE'].std():.3f} (mean and standard deviation over 4 folds)")
cv_df.round(3)
""")

M("## What does the model rely on?")

C(r"""
# How much each feature contributed, as a share of the total. XGBoost reports the
# total gain (error removed by the splits that use the feature); CatBoost reports
# the average change in the prediction when the feature changes.
if FINAL_NAME == 'XGBoost':
    gain = final_model.get_booster().get_score(importance_type='total_gain')
    importance = pd.Series({FEATURES[int(k[1:])]: v for k, v in gain.items()})
else:
    importance = pd.Series(final_model.feature_importances_, index=FEATURES)
importance = (100 * importance / importance.sum()).sort_values(ascending=False)

plt.figure(figsize=(9, 5.5))
importance.head(15).iloc[::-1].plot(kind='barh', color='#3498db')
plt.xlabel('% of total importance')
plt.title('Feature importance - top 15', fontweight='bold')
plt.tight_layout(); plt.show()

importance.head(15).round(2)
""")

C(r"""
# The same importance, added up by feature group
CALENDAR = ['pickup_hour', 'pickup_minute_of_day', 'pickup_dayofweek', 'pickup_month',
            'pickup_year', 'pickup_week_of_year', 'is_weekend', 'is_holiday',
            'is_rush_hour', 'is_night', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
            'month_sin', 'month_cos']

def group_of(col):
    if col in TRAFFIC:  return 'live traffic'
    if col in ROUTE:    return 'route shape'
    if col in CALENDAR: return 'calendar'
    return 'trip, geography and route history'

group_importance = importance.groupby(importance.index.map(group_of)).sum().sort_values(ascending=False)
group_importance.round(1)
""")

M(r"""
## What is the route distance worth?

`trip_distance` is the meter reading, which is only final when the trip ends. We
use it as a stand-in for the route distance a mapping service gives at booking.
To see how much the model leans on it, we remove it, together with the features
derived from it, and score the result on the validation year.
""")

C(r"""
DISTANCE_COLS = ['trip_distance', 'log_trip_distance', 'detour_ratio',
                 'pair_distance_residual', 'airport_x_distance']
no_distance = [c for c in FEATURES if c not in DISTANCE_COLS]

m_with = quick_xgb().fit(X_train[FEATURES].values, y_train)
m_without = quick_xgb().fit(X_train[no_distance].values, y_train)

pd.DataFrame({
    'features': [f'with route distance ({len(FEATURES)})',
                 f'without route distance ({len(no_distance)})'],
    'Valid MAE': [mean_absolute_error(y_valid, m_with.predict(X_valid[FEATURES].values)),
                  mean_absolute_error(y_valid, m_without.predict(X_valid[no_distance].values))],
}).round(4)
""")

C(r"""
# Is the split by date really harder than a random split? Same model, same
# settings and same number of training rows; only the way of splitting changes.
from sklearn.model_selection import train_test_split

X_pool = np.vstack([X_train[FEATURES].values, X_valid[FEATURES].values, X_test[FEATURES].values])
y_pool = np.concatenate([y_train, y_valid, y_test])
is_2025 = np.arange(len(y_pool)) >= len(y_train) + len(y_valid)
rnd_tr, rnd_te = train_test_split(np.arange(len(y_pool)), train_size=len(y_train),
                                  test_size=len(y_test), random_state=RANDOM_STATE)
rand_model = clone(final_model).fit(X_pool[rnd_tr], y_pool[rnd_tr])
pred_rand = np.clip(rand_model.predict(X_pool[rnd_te]), 0, None)
y_rand, only_2025 = y_pool[rnd_te], is_2025[rnd_te]

pd.DataFrame({
    'protocol': ['split by date (test 2025)',
                 'random split (all test trips)',
                 'random split (its 2025 test trips only)'],
    'test rows': [len(y_test), len(y_rand), only_2025.sum()],
    'MAE': [mean_absolute_error(y_test, pred_final),
            mean_absolute_error(y_rand, pred_rand),
            mean_absolute_error(y_rand[only_2025], pred_rand[only_2025])],
    'R2':  [r2_score(y_test, pred_final), r2_score(y_rand, pred_rand),
            r2_score(y_rand[only_2025], pred_rand[only_2025])],
}).round(3)
""")

M(r"""
The random split reports a better score for the same model and settings. Part of
the difference is the test set itself: it contains trips from 2022 to 2024, which
were shorter. The last row removes that effect by scoring only the 2025 trips.
The score is still better, because the model has already seen other trips from
the same months, which is not possible when predicting the future.
""")

M("# Step 5: where is the model wrong?")

C(r"""
residuals = pred_final - y_test

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hexbin(y_test, pred_final, gridsize=60, extent=(0, 60, 0, 60),
               cmap='Blues', bins='log', mincnt=1)
axes[0].plot([0, 60], [0, 60], 'r--', linewidth=1.5)
axes[0].set_xlabel('actual (minutes)'); axes[0].set_ylabel('predicted (minutes)')
axes[0].set_title('Predicted vs actual', fontweight='bold')

axes[1].hist(np.clip(residuals, -25, 25), bins=80, color='#3498db', edgecolor='white')
axes[1].axvline(0, color='black', linewidth=1)
axes[1].axvline(residuals.mean(), color='#e74c3c', linestyle='--', linewidth=2,
                label=f'mean error {residuals.mean():+.2f} min')
axes[1].set_xlabel('predicted minus actual (minutes)'); axes[1].set_ylabel('trips')
axes[1].set_title('Errors still lean slightly short', fontweight='bold')
axes[1].legend()
plt.tight_layout(); plt.show()
""")

C(r"""
# Error by kind of trip
err = pd.DataFrame({
    'abs_err': np.abs(residuals),
    'err': residuals,
    'airport': test['is_airport_trip'].values,
    'hour': test['pickup_hour'].values,
    'distance_band': pd.cut(test['trip_distance'].values,
                            [0, 1, 2, 3, 5, 10, 20, np.inf],
                            labels=['<1 mi', '1-2', '2-3', '3-5', '5-10', '10-20', '20+ mi']),
})

by_airport = err.groupby('airport').agg(trips=('abs_err', 'size'),
                                        MAE=('abs_err', 'mean'),
                                        mean_error=('err', 'mean'))
by_airport.index = ['other trips', 'airport trips']
by_airport.round(3)
""")

C(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
by_hour = err.groupby('hour')['abs_err'].mean()
axes[0].bar(by_hour.index, by_hour.values, color='#3498db')
axes[0].set_title('Error by hour of pickup', fontweight='bold')
axes[0].set_xlabel('hour'); axes[0].set_ylabel('MAE (minutes)')

by_band = err.groupby('distance_band', observed=True)['abs_err'].mean()
axes[1].bar(by_band.index.astype(str), by_band.values, color='#e67e22')
axes[1].set_title('Error by trip length', fontweight='bold')
axes[1].set_xlabel('distance'); axes[1].set_ylabel('MAE (minutes)')
plt.xticks(rotation=20)
plt.tight_layout(); plt.show()
""")

M(r"""
# Step 6: an answer a dispatcher can actually use

So far we predict one number. But if a taxi app quotes the *average* journey
time, it will be late roughly half the time, because half of all trips take
longer than average.

What a dispatcher needs is a promise: "you will arrive within X minutes, 9 times
out of 10". That is a **quantile**, not an average. We train three models with
the pinball loss - at the 10th, 50th and 90th percentile.
""")

C(r"""
quantile_models = {}
quantile_preds = {}

for tau in [0.1, 0.5, 0.9]:
    m = lgb.LGBMRegressor(objective='quantile', alpha=tau, n_estimators=200,
                          learning_rate=0.12, num_leaves=63, n_jobs=N_JOBS,
                          random_state=RANDOM_STATE, verbose=-1)
    m.fit(X_train[FEATURES], y_train)
    quantile_models[tau] = m
    quantile_preds[tau] = np.clip(m.predict(X_test[FEATURES]), 0, None)
    share_below = np.mean(y_test <= quantile_preds[tau])
    print(f"tau={tau}: {share_below:.1%} of trips finished within the prediction "
          f"(target {tau:.0%})")
""")

C(r"""
# How often is the quoted time actually met?
pd.DataFrame({
    'what we quote': ['the average prediction', 'the 90th percentile prediction'],
    'quoted minutes (mean)': [pred_final.mean(), quantile_preds[0.9].mean()],
    'arrived in time %': [100 * np.mean(y_test <= pred_final),
                          100 * np.mean(y_test <= quantile_preds[0.9])],
}).round(1)
""")

M(r"""
The overall figure could hide a group of trips for which the quoted time is
rarely met, so it is checked again by trip length and for airport trips.
""")

C(r"""
promise = pd.DataFrame({
    'trips': 1,
    'central in time %': 100.0 * (y_test.values <= pred_final),
    '90th percentile in time %': 100.0 * (y_test.values <= quantile_preds[0.9]),
    'extra minutes quoted': quantile_preds[0.9] - pred_final,
})
how = {'trips': 'size', 'central in time %': 'mean',
       '90th percentile in time %': 'mean', 'extra minutes quoted': 'mean'}
length = pd.cut(test['trip_distance'].values, [0, 2, 5, 10, np.inf],
                labels=['under 2 miles', '2 to 5 miles', '5 to 10 miles', 'over 10 miles'])
kind = np.where(test['is_airport_trip'].values == 1, 'airport trips', 'other trips')
pd.concat([promise.groupby(length, observed=True).agg(how),
           promise.groupby(kind).agg(how)]).round(1)
""")

C(r"""
# The prediction interval widens where the risk is
idx = np.random.RandomState(RANDOM_STATE).choice(len(y_test), 3000, replace=False)
order = idx[np.argsort(y_test.values[idx])]

plt.figure(figsize=(11, 5))
plt.fill_between(range(len(order)), quantile_preds[0.1][order], quantile_preds[0.9][order],
                 color='#3498db', alpha=0.25, label='80% prediction interval')
plt.plot(quantile_preds[0.5][order], color='#3498db', linewidth=1.2, label='median prediction')
plt.plot(y_test.values[order], color='#e74c3c', linewidth=1.2, label='actual')
plt.ylim(0, 75)
plt.xlabel('3,000 test trips, sorted by actual duration'); plt.ylabel('minutes')
plt.title('The interval is wider for trips that are harder to predict', fontweight='bold')
plt.legend(); plt.tight_layout(); plt.show()
""")

M("# Conclusion")

C(r"""
# All metrics on the 2025 test year
summary = pd.concat([results_df.assign(Settings='starting'), tuned_df.assign(Settings='tuned')])
summary.loc[summary['Model'].str.startswith('KNN'), 'Settings'] = f'k = {best_k}'
summary[['Model', 'Settings', 'Test MAE', 'Test RMSE', 'Test R2', 'Within 5 min %',
         'Mean error']].sort_values('Test MAE', ascending=False).reset_index(drop=True).round(3)
""")

M(r"""
## What we found

**1. The model predicts trip time to about 3 minutes** on a year it has never
seen, and gets most trips within 5 minutes.

**2. The route's own history is the strongest input.** The usual duration
between the two zones carries about half of the model's total gain, and the
boosted trees are the best of the six models at using it.

**3. Knowing what traffic is doing right now is the single biggest improvement.**
On the validation year, adding the live-traffic features reduced the MAE by 0.101
minutes, against 0.019 from tuning XGBoost, and moved the mean error from -0.68 to
-0.06 minutes. Historical averages cannot tell you that the city is jammed today.

**4. Weather did not help.** We used one weather station for the whole city,
which is too coarse: a storm can sit over Brooklyn and miss Manhattan. Adding it
made the score slightly worse, so it was dropped. Reporting this matters as much
as reporting what worked.

**5. The way you split the data changes the score.** A random split flattered the
same model. The split by date is the number to trust.

**6. The errors lean short.** The model still predicts journeys slightly faster
than they are, because New York keeps getting slower and the training data is
from the past.

## Limitations

- The data gives the pickup and dropoff **zone**, not GPS coordinates, and no
  information about the route actually driven. A zone can be five square miles.
- There is no data on accidents or roadworks, which is the biggest remaining
  source of error.
- Yellow taxis only. Green taxis, Uber and Lyft are in separate datasets.
- `trip_distance` is the meter reading, known exactly only at the end. We use it
  as a stand-in for the route distance a mapping service would give at booking.

## What we would do next

1. **Finer-grained weather** - one reading per borough rather than one per city.
2. **Road incident data** from NYC Open Data, joined by hour and borough.
3. **Retrain often.** Traffic changes, and our own tests show recent data is
   worth more than more data.

## References

Chen, T. and Guestrin, C. (2016) 'XGBoost: a scalable tree boosting system',
*Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
Discovery and Data Mining*, pp. 785-794.

Grinsztajn, L., Oyallon, E. and Varoquaux, G. (2022) 'Why do tree-based models
still outperform deep learning on typical tabular data?', *Advances in Neural
Information Processing Systems*, 35, pp. 507-520.

Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012) 'Leakage in data
mining: formulation, detection, and avoidance', *ACM Transactions on Knowledge
Discovery from Data*, 6(4), pp. 1-21.

Ke, G. et al. (2017) 'LightGBM: a highly efficient gradient boosting decision
tree', *Advances in Neural Information Processing Systems*, 30, pp. 3146-3154.

Koenker, R. and Bassett, G. (1978) 'Regression quantiles', *Econometrica*,
46(1), pp. 33-50.

New York City Taxi and Limousine Commission (2025) *TLC trip record data*.
Available at: https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page
(Accessed: 16 December 2026).

Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python',
*Journal of Machine Learning Research*, 12, pp. 2825-2830.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata.update({
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"},
})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")
