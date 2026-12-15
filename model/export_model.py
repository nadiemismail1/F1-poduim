"""
Export the Milestone 1 podium model to a file (run ONCE, outside the application).

The Milestone 1 notebook (F1_Podium_MS1.ipynb, run on Kaggle) trained the models in memory and did not
write them to disk. This script repeats the notebook's code for the submitted model *exactly*
(same cleaning rules 1-10, same 12 features, same season split, same clipping / median fill, same
12-setting Random-Forest grid with random_state=42, same F1-optimal threshold chosen on validation)
and saves the result with joblib. It then checks that the numbers match the MS1 notebook output
(validation PR-AUC 0.719, test PR-AUC 0.684, threshold 0.80, Norris Miami 2024 = 0.723).

The Streamlit application never runs this file: it only LOADS model/podium_model.joblib.

Outputs (in this folder):
  podium_model.joblib   - the fitted RF tuned + preprocessing (gap cap, train medians) + threshold
                          + the LIME training matrix + SHAP global importance (MS1 setup)
  feature_table.csv.gz  - the 12 pre-race features for every start 1950-2024, computed with the
                          MS1 leakage rules (shift(1) form, standings of the previous round)
"""
import os
import json

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

FEATURES = ['grid_pos', 'pitlane_start', 'quali_gap_pct', 'grid_minus_quali', 'drv_podium_5', 'drv_finish_5',
            'drv_starts', 'con_podium_5', 'con_mech_10', 'drv_rank_before', 'con_rank_before', 'home_race']


def read(name):
    return pd.read_csv(os.path.join(DATA, name + ".csv"), na_values='\\N')


# ---------------------------------------------------------------- MS1 section 3: cleaning (rules 1-10)
MECHANICAL = ['Engine', 'Gearbox', 'Transmission', 'Clutch', 'Hydraulics', 'Electrical', 'Radiator',
              'Suspension', 'Brakes', 'Differential', 'Overheating', 'Mechanical', 'Driveshaft',
              'Fuel pressure', 'Water pressure', 'Throttle', 'Steering', 'Technical', 'Electronics',
              'Heat shield fire', 'Exhaust', 'Oil leak', 'Water leak', 'Fuel pump', 'Track rod',
              'Oil pressure', 'Engine fire', 'Wheel rim', 'Pneumatics', 'Wheel bearing', 'Fuel system',
              'Oil line', 'Launch control', 'Power loss', 'Vibrations', 'Drivetrain', 'Ignition',
              'Chassis', 'Battery', 'Halfshaft', 'Crankshaft', 'Alternator', 'Oil pump', 'Fuel leak',
              'Injection', 'Distributor', 'Turbo', 'CV joint', 'Water pump', 'Spark plugs', 'Fuel pipe',
              'Oil pipe', 'Axle', 'Water pipe', 'Magneto', 'Supercharger', 'Engine misfire', 'Power Unit',
              'ERS', 'Brake duct', 'Cooling system']
AMBIGUOUS = ['Wheel', 'Wheel nut', 'Tyre', 'Front wing', 'Rear wing', 'Broken wing', 'Handling', 'Fire',
             'Stalled', 'Fuel', 'Seat', 'Driver Seat', 'Safety belt', 'Undertray']
ACCIDENT = ['Accident', 'Collision', 'Spun off', 'Collision damage', 'Fatal accident', 'Damage', 'Debris',
            'Puncture', 'Tyre puncture']
HOME_COUNTRY = {
    'American': ['USA'], 'American-Italian': ['USA', 'Italy'], 'Argentine': ['Argentina'],
    'Argentine-Italian': ['Argentina', 'Italy'], 'Australian': ['Australia'], 'Austrian': ['Austria'],
    'Belgian': ['Belgium'], 'Brazilian': ['Brazil'], 'British': ['UK'], 'Canadian': ['Canada'],
    'Chilean': ['Chile'], 'Chinese': ['China'], 'Colombian': ['Colombia'], 'Czech': ['Czech Republic'],
    'Danish': ['Denmark'], 'Dutch': ['Netherlands'], 'East German': ['Germany'], 'Finnish': ['Finland'],
    'French': ['France'], 'German': ['Germany'], 'Hungarian': ['Hungary'], 'Indian': ['India'],
    'Indonesian': ['Indonesia'], 'Irish': ['Ireland'], 'Italian': ['Italy'], 'Japanese': ['Japan'],
    'Liechtensteiner': ['Liechtenstein'], 'Malaysian': ['Malaysia'], 'Mexican': ['Mexico'],
    'Monegasque': ['Monaco'], 'New Zealander': ['New Zealand'], 'Polish': ['Poland'],
    'Portuguese': ['Portugal'], 'Rhodesian': ['Rhodesia'], 'Russian': ['Russia'],
    'South African': ['South Africa'], 'Spanish': ['Spain'], 'Swedish': ['Sweden'], 'Swiss': ['Switzerland'],
    'Thai': ['Thailand'], 'Uruguayan': ['Uruguay'], 'Venezuelan': ['Venezuela']}


def status_group(s):
    if s == 'Finished' or s.startswith('+'):
        return 'finished'
    if s in MECHANICAL:
        return 'mechanical'
    if s in AMBIGUOUS:
        return 'ambiguous'
    if s in ACCIDENT:
        return 'accident'
    if s == 'Retired':
        return 'retired'
    return 'other'


def to_seconds(t):
    try:
        parts = str(t).split(':')
        if len(parts) == 2:
            return int(parts[0]) * 60 + float(parts[1])
        return float(parts[0])
    except ValueError:
        return np.nan


def build_feature_table():
    results, races, circuits = read('results'), read('races'), read('circuits')
    drivers, qualifying, status = read('drivers'), read('qualifying'), read('status')
    driver_standings, constructor_standings = read('driver_standings'), read('constructor_standings')

    # rule 1
    races['date'] = pd.to_datetime(races['date'])
    drivers['dob'] = pd.to_datetime(drivers['dob'])
    for q in ['q1', 'q2', 'q3']:
        qualifying[q + '_s'] = qualifying[q].apply(to_seconds)
        qualifying.loc[qualifying[q + '_s'] > 300, q + '_s'] = np.nan

    df = results.merge(races[['raceId', 'year', 'round', 'circuitId', 'name', 'date']], on='raceId', how='left')
    df = df.merge(status, on='statusId', how='left')
    # rule 3: Indianapolis 500
    df = df[df['name'] != 'Indianapolis 500'].copy()
    # rule 4: non-starters
    not_started = ['Did not qualify', 'Did not prequalify', 'Withdrew', '107% Rule']
    fw = df['positionText'].isin(['F', 'W'])
    status_0laps = df['status'].isin(not_started) & (df['laps'] == 0)
    df = df[~(fw | status_0laps)].copy()
    # rule 5: shared drives
    df['grid_rank'] = df['grid'].replace(0, 999)
    df = df.sort_values(['raceId', 'driverId', 'grid_rank', 'resultId'])
    df = df.drop_duplicates(['raceId', 'driverId'], keep='first').drop(columns='grid_rank')
    # rule 6: grid 0
    g0 = df['grid'] == 0
    df['field'] = df.groupby('raceId')['driverId'].transform('count')
    df['pitlane_start'] = g0.astype(int)
    df['grid_pos'] = df['grid'].where(~g0, df['field'])
    # rule 7: target
    df['podium'] = (df['positionOrder'] <= 3).astype(int)
    # rule 8: standings of the previous round
    ds = driver_standings.merge(races[['raceId', 'year', 'round']], on='raceId')
    ds['round'] = ds['round'] + 1
    ds = ds.rename(columns={'points': 'drv_pts_before', 'position': 'drv_rank_before'})
    cs = constructor_standings.merge(races[['raceId', 'year', 'round']], on='raceId')
    cs['round'] = cs['round'] + 1
    cs = cs.rename(columns={'points': 'con_pts_before', 'position': 'con_rank_before'})
    df = df.merge(ds[['year', 'round', 'driverId', 'drv_pts_before', 'drv_rank_before']],
                  on=['year', 'round', 'driverId'], how='left')
    df = df.merge(cs[['year', 'round', 'constructorId', 'con_pts_before', 'con_rank_before']],
                  on=['year', 'round', 'constructorId'], how='left')
    df['drv_pts_before'] = df['drv_pts_before'].fillna(0)
    df['con_pts_before'] = df['con_pts_before'].fillna(0)
    # rule 9: home race
    circuits['country'] = circuits['country'].replace({'United States': 'USA'})
    drivers['nationality'] = drivers['nationality'].str.strip().replace({'Argentinian': 'Argentine'})
    df = df.merge(drivers[['driverId', 'nationality']], on='driverId', how='left')
    df = df.merge(circuits[['circuitId', 'country']], on='circuitId', how='left')
    df['home_race'] = [int(c in HOME_COUNTRY[n]) for n, c in zip(df['nationality'], df['country'])]
    # rule 10: status groups
    df['status_group'] = df['status'].apply(status_group)
    cols = ['raceId', 'year', 'round', 'date', 'name', 'circuitId', 'country', 'driverId', 'nationality',
            'constructorId', 'grid', 'grid_pos', 'pitlane_start', 'field', 'drv_pts_before', 'drv_rank_before',
            'con_pts_before', 'con_rank_before', 'home_race', 'positionOrder', 'laps', 'status', 'status_group',
            'podium']
    df = df[cols].sort_values(['year', 'round', 'grid_pos']).reset_index(drop=True)

    # ------------------------------------------------------------ MS1 section 8: features
    q = qualifying[['raceId', 'driverId', 'q1_s', 'q2_s', 'q3_s']].copy()
    q['best_s'] = q[['q1_s', 'q2_s', 'q3_s']].min(axis=1)
    q['pole_s'] = q.groupby('raceId')['best_s'].transform('min')
    q['gap_pct'] = 100 * (q['best_s'] - q['pole_s']) / q['pole_s']

    feat = df.sort_values(['date', 'raceId', 'grid_pos']).reset_index(drop=True)
    gap = q[['raceId', 'driverId', 'gap_pct']].rename(columns={'gap_pct': 'quali_gap_pct'})
    quali_pos = qualifying[['raceId', 'driverId', 'position']].rename(columns={'position': 'quali_pos'})
    feat = feat.merge(gap, on=['raceId', 'driverId'], how='left')
    feat = feat.merge(quali_pos, on=['raceId', 'driverId'], how='left')
    feat['grid_minus_quali'] = feat['grid_pos'] - feat['quali_pos']

    def mean_of_previous(s, n):
        return s.shift(1).rolling(n, min_periods=1).mean()

    feat['finished'] = (feat['status_group'] == 'finished').astype(int)
    g = feat.groupby('driverId')
    feat['drv_podium_5'] = g['podium'].transform(lambda s: mean_of_previous(s, 5))
    feat['drv_finish_5'] = g['finished'].transform(lambda s: mean_of_previous(s, 5))
    feat['drv_starts'] = g.cumcount()
    feat['mechanical'] = (feat['status_group'] == 'mechanical').astype(int)
    con = feat.groupby(['constructorId', 'raceId', 'date']).agg(podium_share=('podium', 'mean'),
                                                                mech_share=('mechanical', 'mean')).reset_index()
    con = con.sort_values(['constructorId', 'date'])
    gc = con.groupby('constructorId')
    con['con_podium_5'] = gc['podium_share'].transform(lambda s: mean_of_previous(s, 5))
    con['con_mech_10'] = gc['mech_share'].transform(lambda s: mean_of_previous(s, 10))
    feat = feat.merge(con[['constructorId', 'raceId', 'con_podium_5', 'con_mech_10']],
                      on=['constructorId', 'raceId'], how='left')
    return feat


def best_f1_threshold(y, prob):
    thresholds = np.arange(0.05, 0.96, 0.01)
    f1s = [f1_score(y, (prob >= t).astype(int)) for t in thresholds]
    return thresholds[int(np.argmax(f1s))]


def main():
    feat = build_feature_table()

    # ------------------------------------------------------------ MS1 sections 10-11: split + preprocessing
    model_df = feat[feat['year'] >= 2003].reset_index(drop=True)
    train = model_df[model_df['year'] <= 2019]
    val = model_df[model_df['year'].between(2020, 2021)]
    test = model_df[model_df['year'] >= 2022]
    X_train_raw, y_train = train[FEATURES].copy(), train['podium']
    X_val_raw, y_val = val[FEATURES].copy(), val['podium']
    X_test_raw, y_test = test[FEATURES].copy(), test['podium']
    gap_cap = X_train_raw['quali_gap_pct'].quantile(0.99)
    for x in (X_train_raw, X_val_raw, X_test_raw):
        x['quali_gap_pct'] = x['quali_gap_pct'].clip(upper=gap_cap)
    train_medians = X_train_raw.median()
    X_train_filled = X_train_raw.fillna(train_medians)
    X_val_filled = X_val_raw.fillna(train_medians)
    X_test_filled = X_test_raw.fillna(train_medians)

    # ------------------------------------------------------------ MS1 section 13.1: tuned forest
    best_score, rf_tuned, best_params = -1, None, None
    for depth in [None, 5, 10, 15]:
        for leaf in [1, 5, 20]:
            rf = RandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=leaf,
                                        random_state=42, class_weight='balanced')
            rf.fit(X_train_filled, y_train)
            s = average_precision_score(y_val, rf.predict_proba(X_val_filled)[:, 1])
            if s > best_score:
                best_score, rf_tuned, best_params = s, rf, (depth, leaf)
    p_val = rf_tuned.predict_proba(X_val_filled)[:, 1]
    p_test = rf_tuned.predict_proba(X_test_filled)[:, 1]
    threshold = float(round(best_f1_threshold(y_val, p_val), 2))
    val_ap = average_precision_score(y_val, p_val)
    test_ap = average_precision_score(y_test, p_test)

    # ------------------------------------------------------------ MS1 section 18: SHAP global importance
    import shap
    explainer = shap.TreeExplainer(rf_tuned)
    sv = explainer(X_test_filled)[:, :, 1]
    mean_abs = pd.Series(np.abs(sv.values).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    # direction of the global effect: correlation between feature value and its SHAP value on test
    direction = {}
    for i, f in enumerate(FEATURES):
        v = X_test_filled[f].values
        c = np.corrcoef(v, sv.values[:, i])[0, 1] if np.std(v) > 0 else 0.0
        direction[f] = 'higher value -> higher podium probability' if c > 0 else 'higher value -> lower podium probability'
    global_shap = [{'feature': f, 'mean_abs_shap': round(float(mean_abs[f]), 4), 'direction': direction[f]}
                   for f in mean_abs.index]

    # ------------------------------------------------------------ checks against the MS1 notebook output
    norris = test[(test['driverId'] == 846) & (test['year'] == 2024) & (test['name'] == 'Miami Grand Prix')].index[0]
    norris_p = rf_tuned.predict_proba(X_test_filled.loc[[norris]])[0, 1]
    print(f'rows train/val/test: {len(train)}/{len(val)}/{len(test)}  (MS1: 6783/775/1352)')
    print(f'best params {best_params} (MS1: (10, 20)) | val PR-AUC {val_ap:.3f} (MS1 0.719) | '
          f'test PR-AUC {test_ap:.3f} (MS1 0.684) | threshold {threshold:.2f} (MS1 0.80)')
    print(f'Norris Miami 2024 probability {norris_p:.3f} (MS1 0.723)')
    print(f'gap cap {gap_cap:.3f}')
    print('global SHAP:', [(g['feature'], g['mean_abs_shap']) for g in global_shap])

    bundle = {
        'model': rf_tuned,
        'model_name': 'Random Forest (tuned) - MS1 submitted model',
        'features': FEATURES,
        'gap_cap': float(gap_cap),
        'train_medians': train_medians.to_dict(),
        'threshold': threshold,
        'best_params': {'max_depth': best_params[0], 'min_samples_leaf': best_params[1]},
        'lime_training_data': X_train_filled.values,          # MS1 LIME setup: LimeTabularExplainer(X_train_filled)
        'shap_base_value': float(np.ravel(explainer.expected_value)[1]),
        'global_shap': global_shap,
        'metrics': {'validation_pr_auc': round(float(val_ap), 3), 'test_pr_auc': round(float(test_ap), 3)},
        'train_ranges': {f: [float(X_train_raw[f].min()), float(X_train_raw[f].max())] for f in FEATURES},
        'sklearn_version': sklearn.__version__,
    }
    joblib.dump(bundle, os.path.join(HERE, 'podium_model.joblib'), compress=3)

    out = feat[['raceId', 'year', 'round', 'date', 'name', 'circuitId', 'driverId', 'constructorId',
                'positionOrder', 'podium', 'status'] + FEATURES]
    out.to_csv(os.path.join(HERE, 'feature_table.csv.gz'), index=False, compression='gzip')
    with open(os.path.join(HERE, 'global_shap.json'), 'w') as f:
        json.dump(global_shap, f, indent=2)
    print('saved podium_model.joblib, feature_table.csv.gz, global_shap.json')


if __name__ == '__main__':
    main()
