"""
Podium prediction explainer (brief section 4).

* Loads the saved Milestone 1 model (Random Forest, tuned) together with its full preprocessing
  (quali-gap clipping cap, train medians, F1-optimal threshold 0.80) from model/podium_model.joblib.
  Nothing is fitted here.
* Pre-race features for a known driver + race come from model/feature_table.csv.gz, which was computed from
  the Milestone 1 CSVs with the Milestone 1 leakage rules (form = shift(1) rolling means of EARLIER starts,
  standings = after the PREVIOUS round). The graph schema is not extended for them.
* The local explanation is computed live for the scored row with the MS1 explainer setup:
  shap.TreeExplainer(model) on the unscaled, filled features (class "podium"), and LIME
  LimeTabularExplainer(X_train_filled, discretize_continuous=True, random_state=42), num_features=8.
"""
import os
import math

import joblib
import numpy as np
import pandas as pd

from . import config

# ---------------------------------------------------------------------- input design (section 4.a.2)
# range = what the 2003-2024 data contain (the model's training/validation/test seasons) - see README
FEATURE_SPECS = {
    'grid_pos': dict(label='Starting grid position', unit='slot', kind='int', min=1, max=24, step=1,
                     help='Grid slot the car starts from (1 = pole). Range 1-24: the largest field since 2003 had 24 cars. '
                          'Pit-lane starters use the last slot and tick "pit-lane start".',
                     meaning='starting grid slot, 1 = pole'),
    'pitlane_start': dict(label='Pit-lane start', unit='yes/no', kind='bool', min=0, max=1,
                          help='Tick if the car starts from the pit lane (grid 0 in the data).',
                          meaning='1 = starts from the pit lane'),
    'quali_gap_pct': dict(label='Qualifying gap to pole', unit='%', kind='float', min=0.0, max=46.0, step=0.05,
                          help='Best qualifying lap vs pole lap, in percent (0 = pole). Range 0-46 % (largest gap in '
                               '2003-2024 was 45.6 %, wet sessions). The model caps values at 12.46 % (MS1 train 99th percentile).',
                          meaning='percent slower than the pole lap in qualifying'),
    'grid_minus_quali': dict(label='Grid minus qualifying position', unit='places', kind='int', min=-8, max=23, step=1,
                             help='Positive = starts further back than qualified (grid penalty); negative = promoted. '
                                  'Range -8 to +23 seen in 2003-2024.',
                             meaning='grid slot minus qualifying position (positive = penalty)'),
    'drv_podium_5': dict(label="Driver's podium share, last 5 starts", unit='0-1', kind='float', min=0.0, max=1.0, step=0.2,
                         help='Podiums in the previous 5 starts divided by 5 (e.g. 2 podiums = 0.4). 0-1.',
                         meaning="share of the driver's last 5 starts that ended on the podium"),
    'drv_finish_5': dict(label="Driver's finish share, last 5 starts", unit='0-1', kind='float', min=0.0, max=1.0, step=0.2,
                         help='Classified finishes in the previous 5 starts divided by 5. 0-1.',
                         meaning="share of the driver's last 5 starts he finished"),
    'drv_starts': dict(label='Earlier career starts', unit='races', kind='int', min=0, max=450, step=1,
                       help='Number of World Championship starts before this race. 0-450 (most in the data: 401).',
                       meaning='number of earlier career starts (experience)'),
    'con_podium_5': dict(label="Team's podium share, last 5 races", unit='0-1', kind='float', min=0.0, max=1.0, step=0.1,
                         help="Average share of the team's cars on the podium over its previous 5 races. 0-1.",
                         meaning="share of the team's cars on the podium over its last 5 races"),
    'con_mech_10': dict(label="Team's mechanical-failure share, last 10 races", unit='0-1', kind='float', min=0.0, max=1.0, step=0.05,
                        help="Average share of the team's cars that retired with a mechanical failure in its previous 10 races. 0-1.",
                        meaning="share of the team's cars retiring with a mechanical failure over its last 10 races"),
    'drv_rank_before': dict(label="Driver's championship position before the race", unit='position', kind='int', min=1, max=27, step=1,
                            help='Standing after the previous round (1 = leader). Range 1-27 in 2003-2024. '
                                 'Leave empty only for round 1 and tick "no standings yet".',
                            meaning="driver's championship position after the previous round"),
    'con_rank_before': dict(label="Team's championship position before the race", unit='position', kind='int', min=1, max=12, step=1,
                            help="Constructors' standing after the previous round. Range 1-12 in 2003-2024.",
                            meaning="team's constructors' championship position after the previous round"),
    'home_race': dict(label='Home race', unit='yes/no', kind='bool', min=0, max=1,
                      help="Tick if the circuit is in the driver's home country.",
                      meaning="1 = the race is in the driver's home country"),
}
RANKS = ('drv_rank_before', 'con_rank_before')


class PodiumModel:
    def __init__(self, model_path=None, feature_table=None):
        b = joblib.load(model_path or config.PATHS['model'])
        self.bundle = b
        self.model = b['model']
        self.features = b['features']
        self.gap_cap = b['gap_cap']
        self.medians = b['train_medians']
        self.threshold = b['threshold']
        self.global_shap = b['global_shap']
        self.table = pd.read_csv(feature_table or config.PATHS['feature_table'], parse_dates=['date'])
        self._shap = None
        self._lime = None

    # ------------------------------------------------------------------ prefill from the CSV features
    def prefill(self, driver_id, race=None, constructor_id=None, user_values=None):
        """Return {feature: {'value', 'source'}}, race info and the driver's row (if he started that race).
        source: 'message' (user typed it), 'csv' (computed from the MS1 CSVs, pre-race), 'default' (train median)."""
        user_values = user_values or {}
        out, info = {}, {'race_known': False}
        row = None
        if race is not None:
            r = self.table[(self.table['driverId'] == driver_id) & (self.table['raceId'] == race['id'])]
            if len(r):
                row = r.iloc[0]
                info.update(race_known=True, constructor_id=int(row['constructorId']))
        if row is None and race is not None:
            row = self._estimate_row(driver_id, race, constructor_id)
            info['estimated'] = True
        for f in self.features:
            if f in user_values and user_values[f] is not None:
                out[f] = {'value': user_values[f], 'source': 'message'}
            elif row is not None and f in row and not pd.isnull(row[f]):
                out[f] = {'value': _clean(row[f], f), 'source': 'csv'}
            else:
                out[f] = {'value': _clean(self.medians[f], f), 'source': 'default'}
        if 'grid_pos' in user_values and 'grid_minus_quali' not in user_values and info.get('race_known'):
            out['grid_minus_quali'] = {'value': 0, 'source': 'default'}   # the typed grid replaces the real one
        return out, info

    def _estimate_row(self, driver_id, race, constructor_id):
        """Driver/team form features for a race the driver did not start (or a race not in the data):
        from his/its starts strictly before the race date (same rules as MS1)."""
        date = pd.Timestamp(race['date'])
        d = self.table[(self.table['driverId'] == driver_id) & (self.table['date'] < date)].sort_values('date')
        est = {}
        if len(d):
            last5 = d.tail(5)
            est['drv_podium_5'] = float(last5['podium'].mean())
            est['drv_finish_5'] = float(last5['status'].apply(lambda s: s == 'Finished' or str(s).startswith('+')).mean())
            est['drv_starts'] = int(len(d))
            if constructor_id is None:
                constructor_id = int(d.iloc[-1]['constructorId'])
        if constructor_id is not None:
            c = self.table[(self.table['constructorId'] == constructor_id) & (self.table['date'] < date)]
            per_race = c.groupby(['raceId', 'date']).agg(p=('podium', 'mean')).reset_index().sort_values('date')
            if len(per_race):
                est['con_podium_5'] = float(per_race.tail(5)['p'].mean())
        return pd.Series(est) if est else None

    # ------------------------------------------------------------------ validation (manual input)
    def validate(self, values):
        """values: {feature: number or None}. Returns a list of error messages (empty = valid)."""
        errors = []
        for f in self.features:
            spec = FEATURE_SPECS[f]
            v = values.get(f)
            if v is None or (isinstance(v, float) and math.isnan(v)):
                if f in RANKS and values.get('_no_standings'):
                    continue
                errors.append(f"{spec['label']}: missing - please enter a value ({spec['min']}-{spec['max']} {spec['unit']}).")
                continue
            try:
                x = float(v)
            except (TypeError, ValueError):
                errors.append(f"{spec['label']}: '{v}' is not a number.")
                continue
            if x < spec['min'] or x > spec['max']:
                errors.append(f"{spec['label']}: {v} is outside the valid range {spec['min']}-{spec['max']} {spec['unit']}.")
            elif spec['kind'] in ('int', 'bool') and not float(x).is_integer():
                errors.append(f"{spec['label']}: must be a whole number.")
        return errors

    # ------------------------------------------------------------------ prediction
    def preprocess(self, values):
        """Exactly the MS1 inference preprocessing: clip the qualifying gap at the train cap, fill gaps with
        the train medians. (The Random Forest uses unscaled features, as in MS1.)"""
        row = pd.DataFrame([{f: values.get(f) for f in self.features}], dtype=float)
        row['quali_gap_pct'] = row['quali_gap_pct'].clip(upper=self.gap_cap)
        return row.fillna(self.medians)

    def predict(self, values):
        X = self.preprocess(values)
        p = float(self.model.predict_proba(X)[0, 1])
        return {'probability': p, 'podium': p >= self.threshold, 'threshold': self.threshold, 'row': X}

    def shap_local(self, X):
        import shap
        if self._shap is None:
            self._shap = shap.TreeExplainer(self.model)           # MS1 setup
        sv = self._shap(X)[:, :, 1]                                 # class "podium"
        return sv[0]

    def lime_local(self, X, num_features=8):
        import lime.lime_tabular
        if self._lime is None:
            self._lime = lime.lime_tabular.LimeTabularExplainer(
                self.bundle['lime_training_data'], feature_names=self.features,
                class_names=['no podium', 'podium'], discretize_continuous=True, random_state=42)   # MS1 setup
        return self._lime.explain_instance(X.values[0], self.model.predict_proba, num_features=num_features)

    def contributions(self, shap_row, top=3):
        vals = list(zip(self.features, shap_row.values, X_values(shap_row)))
        pos = sorted([v for v in vals if v[1] > 0], key=lambda v: -v[1])[:top]
        neg = sorted([v for v in vals if v[1] < 0], key=lambda v: v[1])[:top]
        fmt = lambda v: {'name': v[0], 'pp': round(float(v[1]) * 100, 1), 'value': _clean(v[2], v[0])}
        return [fmt(v) for v in pos], [fmt(v) for v in neg]


def X_values(shap_row):
    return shap_row.data


def _clean(v, f):
    spec = FEATURE_SPECS.get(f, {})
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if spec.get('kind') in ('int', 'bool'):
        return int(round(float(v)))
    return round(float(v), 3)


def fallback_explanation(pred, pos, neg):
    """Used when the language model is not reachable: the SHAP numbers read out directly."""
    cls = 'podium' if pred['podium'] else 'not podium'
    up = ', '.join(f"{c['name']} (+{c['pp']:.1f} pp)" for c in pos) or 'none'
    down = ', '.join(f"{c['name']} ({c['pp']:.1f} pp)" for c in neg) or 'none'
    return (f"Podium probability {pred['probability'] * 100:.1f}% (threshold {pred['threshold']:.2f}) -> {cls}. "
            f"Pushed up by: {up}. Pushed down by: {down}. These are the features the model relies on, not causes.")


# ---------------------------------------------------------------------- parse pre-race info from a chat message
import re  # noqa: E402

ORD = r"(?:st|nd|rd|th)?"


def parse_feature_values(text):
    """Pre-race values the user typed in a chat message, e.g. 'starting 3rd', 'from pole', '0.4% off pole',
    'from the pit lane', 'his home race', '2nd in the championship', 'team 1st in the constructors'."""
    t = text.lower()
    v = {}
    if re.search(r"\bfrom (the )?pole\b|\bon pole\b|\bpole position start", t):
        v['grid_pos'] = 1
    m = re.search(r"\b(?:start(?:s|ing)?|starting|lines? up|grid(?: slot| position)?)\s*(?:from|on|in|at)?\s*(?:p|position\s*|slot\s*)?(\d{1,2})" + ORD + r"\b", t) \
        or re.search(r"\bfrom p(\d{1,2})\b", t) or re.search(r"\bfrom (\d{1,2})" + ORD + r"( place| on the grid)?\b", t)
    if m:
        v['grid_pos'] = int(m.group(1))
    if re.search(r"\bfront row\b", t) and 'grid_pos' not in v:
        v['grid_pos'] = 2
    if re.search(r"\bsecond row\b", t) and 'grid_pos' not in v:
        v['grid_pos'] = 3
    if re.search(r"\bpit ?lane\b", t):
        v['pitlane_start'] = 1
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s*(?:off|behind|slower than|from|to|down on)?\s*(?:the )?pole", t)
    if m:
        v['quali_gap_pct'] = float(m.group(1))
    m = re.search(r"\bqualif(?:ies|ied|ying)?\s*(?:in\s*)?(?:p)?(\d{1,2})" + ORD + r"\b", t)
    if m and 'grid_pos' in v:
        v['grid_minus_quali'] = v['grid_pos'] - int(m.group(1))
    elif m:
        v['grid_pos'] = int(m.group(1))
        v['grid_minus_quali'] = 0
    if re.search(r"\bhome (race|grand prix|gp)\b", t):
        v['home_race'] = 1
    m = re.search(r"\b(\d{1,2})" + ORD + r"\s+in the (?:drivers'?\s*)?(?:championship|standings)", t) or \
        re.search(r"\b(?:championship|standings) (?:position|place)\s*(?:of\s*)?(\d{1,2})\b", t) or \
        re.search(r"\b(?:leads|leading) the (?:drivers'? )?championship\b()", t)
    if m:
        v['drv_rank_before'] = int(m.group(1)) if m.group(1) else 1
    m = re.search(r"\bteam (?:is |sits |lies )?(\d{1,2})" + ORD + r"\s+in the constructors", t)
    if m:
        v['con_rank_before'] = int(m.group(1))
    m = re.search(r"\b(\d)\s+podiums?\s+in\s+(?:his|the|their)?\s*last\s+5", t)
    if m:
        v['drv_podium_5'] = min(1.0, int(m.group(1)) / 5)
    m = re.search(r"\b(\d{1,3})(?:th|st|nd|rd)?\s+(?:career\s+)?start\b", t)
    if m:
        v['drv_starts'] = max(0, int(m.group(1)) - 1)
    return v
