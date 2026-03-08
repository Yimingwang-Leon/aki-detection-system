import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from collections import defaultdict

class AKIDetector:

    def __init__(self, model_path, history_path):
        self.model_path = model_path
        self.history_path = history_path
        # Initialise a dict to store patient info
        self.patient_info = {}
        # Initialise a dict to store patient history
        self.patient_history = {}
        # Load the model
        self.model = self.load_model(model_path)
        # Load patient history
        self.load_history(history_path)

    def load_model(self, model_path):
        '''Loads the pre-trained model.'''
        model = joblib.load(model_path)
        return model

    def load_history(self, history_path):
        '''Load patient history from CSV file.'''
        df = pd.read_csv(history_path)

        date_cols = sorted([c for c in df.columns if "creatinine_date_" in c])
        res_cols = sorted([c for c in df.columns if "creatinine_result_" in c])

        self.patient_history = {}

        for _, row in df.iterrows():
            mrn = row['mrn']
            measurements = []

            for date_col, res_col in zip(date_cols, res_cols):
                if pd.notna(row[date_col]) and pd.notna(row[res_col]):
                    dt = pd.to_datetime(row[date_col])
                    val = float(row[res_col])
                    measurements.append({'dt': dt, 'val': val})

            measurements.sort(key=lambda x: x['dt'])

            self.patient_history[mrn] = measurements

    def update_patient_info(self, mrn, birth_date, sex):
        '''Get information from PID segment and update patient info dict.'''
        # Parse birth_date if it's a string
        if isinstance(birth_date, str):
            birth_date = pd.to_datetime(birth_date)
        self.patient_info[mrn] = {
            'birth_date' : birth_date,
            'sex' : sex
        }

    def add_creatinine_result(self, mrn, result, timestamp):
        '''Add a new creatinine result to the patinent history.'''
        # If patient not in history, initialise their info
        if mrn not in self.patient_history:
            self.patient_history[mrn] = []

        self.patient_history[mrn].append({'dt': timestamp, 'val': result})
        self.patient_history[mrn].sort(key=lambda x: x['dt'])

    def extract_features(self, mrn, current_time):
        '''Feature engineering for AKI detection.'''
        # Check if patient has history
        if mrn not in self.patient_info:
            return None
        if mrn not in self.patient_history:
            return None

        patient = self.patient_info[mrn]
        history = self.patient_history[mrn]

        # Calculate age: current_year - birth_year
        birth_year = patient['birth_date'].year
        age = current_time.year - birth_year

        # Sex
        sex = 1 if patient['sex'].upper() == "M" else 0

        # Is child
        is_child = 1 if age < 18 else 0

        # Sort history by date
        history.sort(key=lambda x: x['dt'])

        # Latest measurement
        latest_measurement = history[-1]
        c1 = latest_measurement['val']
        t_now = latest_measurement['dt']

        if current_time > t_now:
            t_now = current_time

        # Time boundaries
        t_7d = t_now - pd.Timedelta(days=7)
        t_8d = t_now - pd.Timedelta(days=8)
        t_48h = t_now - pd.Timedelta(hours=48)
        t_365d = t_now - pd.Timedelta(days=365)

        # Get measurements in different time windows
        measurements_7d = [m for m in history if m['dt'] >= t_7d]
        measurements_48h = [m for m in history if m['dt'] >= t_48h]
        measurements_365d = [m for m in history if m['dt'] >= t_365d]
        measurements_8_365d = [m for m in history if t_365d <= m['dt'] <= t_8d]

        recent_7d = [m['val'] for m in measurements_7d]
        recent_48h = [m['val'] for m in measurements_48h]
        historical = [m['val'] for m in measurements_8_365d]

        # RV1: minimum in last 7 days
        if not recent_7d:
            recent_7d = [m['val'] for m in history]
            if not recent_7d:
                return None
        rv1 = min(recent_7d)

        # RV2: median between 8 and 365 days
        rv2 = np.median(historical) if historical else rv1

        # Core ratios
        ratio_rv1 = c1 / rv1 if rv1 > 0 else 1.0
        ratio_rv2 = c1 / rv2 if rv2 > 0 else 1.0
        higher_ratio = max(ratio_rv1, ratio_rv2)

        # AKI algorithm thresholds
        if higher_ratio >= 3.0:
            aki_stage_ratio = 3
        elif higher_ratio >= 2.0:
            aki_stage_ratio = 2
        elif higher_ratio >= 1.5:
            aki_stage_ratio = 1
        else:
            aki_stage_ratio = 0

        ratio_ge_15 = 1 if higher_ratio >= 1.5 else 0
        ratio_ge_20 = 1 if higher_ratio >= 2.0 else 0
        ratio_ge_30 = 1 if higher_ratio >= 3.0 else 0

        # D: absolute increase in creatinine over the last 48 hours
        if not recent_48h:
            recent_48h = [m['val'] for m in history]
            if not recent_48h:
                return None
        d = c1 - min(recent_48h)
        d_above_26 = 1 if d > 26 else 0

        # Absolute value thresholds
        c1_above_354 = 1 if c1 > 354 else 0

        # 7-day increase features
        min_7d = min(recent_7d) if recent_7d else c1
        increase_7d = c1 - min_7d
        increase_26_in_7d = 1 if increase_7d > 26 else 0

        # Temporal features
        num_measurements_7d = len(measurements_7d)
        num_measurements_48h = len(measurements_48h)
        num_measurements_365d = len(measurements_365d)
        has_history_8_365d = 1 if len(measurements_8_365d) > 0 else 0

        # Days since previous measurement
        if len(history) >= 2:
            prev_measurement = history[-2]
            days_since_prev = (t_now - prev_measurement['dt']).total_seconds() / 86400
        else:
            days_since_prev = 365  # Default if no previous measurement

        # Statistical features for 7-day window
        if recent_7d:
            max_7d = max(recent_7d)
            min_7d = min(recent_7d)
            range_7d = max_7d - min_7d
            mean_7d = np.mean(recent_7d)
            std_7d = np.std(recent_7d) if len(recent_7d) > 1 else 0
            cv_7d = std_7d / mean_7d if mean_7d > 0 else 0
        else:
            max_7d = c1
            min_7d = c1
            range_7d = 0
            mean_7d = c1
            std_7d = 0
            cv_7d = 0

        # Mean for 365-day window
        vals_365d = [m['val'] for m in measurements_365d]
        mean_365d = np.mean(vals_365d) if vals_365d else c1

        # Trend features
        if historical:
            trend_long = c1 - np.median(historical)
        else:
            trend_long = 0

        # Rate of change (creatinine change per day over 7 days)
        if len(history) >= 2 and num_measurements_7d >= 2:
            earliest_7d_list = [h for h in history if h['dt'] >= t_7d]
            if earliest_7d_list:
                earliest_7d = min(earliest_7d_list, key=lambda x: x['dt'])
                time_diff = (t_now - earliest_7d['dt']).total_seconds() / 86400
                rate_of_change = (c1 - earliest_7d['val']) / time_diff if time_diff > 0 else 0
            else:
                rate_of_change = 0
        else:
            rate_of_change = 0

        delta_from_rv2 = c1 - rv2 if rv2 > 0 else 0

        # Interaction features
        aki_combined_risk = 1 if (ratio_ge_15 == 1 or d_above_26 == 1) else 0
        age_ratio_interaction = higher_ratio * (age / 50)

        features = {
            # Basic demographics
            'age': age,
            'sex': sex,
            'is_child': is_child,

            # Core creatinine values
            'c1': c1,
            'rv1': rv1,
            'rv2': rv2,

            # Core ratios
            'ratio_rv1': ratio_rv1,
            'ratio_rv2': ratio_rv2,
            'higher_ratio': higher_ratio,

            # AKI algorithm thresholds
            'aki_stage_ratio': aki_stage_ratio,
            'ratio_ge_15': ratio_ge_15,
            'ratio_ge_20': ratio_ge_20,
            'ratio_ge_30': ratio_ge_30,

            # D value features
            'd': d,
            'd_above_26': d_above_26,

            # Absolute value thresholds
            'c1_above_354': c1_above_354,

            # 7-day increase features
            'increase_7d': increase_7d,
            'increase_26_in_7d': increase_26_in_7d,

            # Temporal features
            'num_measurements_7d': num_measurements_7d,
            'num_measurements_48h': num_measurements_48h,
            'num_measurements_365d': num_measurements_365d,
            'has_history_8_365d': has_history_8_365d,
            'days_since_prev': days_since_prev,

            # Statistical features
            'max_7d': max_7d,
            'min_7d': min_7d,
            'range_7d': range_7d,
            'std_7d': std_7d,
            'mean_7d': mean_7d,
            'mean_365d': mean_365d,
            'cv_7d': cv_7d,

            # Trend features
            'trend_long': trend_long,
            'rate_of_change': rate_of_change,
            'delta_from_rv2': delta_from_rv2,

            # Interaction features
            'aki_combined_risk': aki_combined_risk,
            'age_ratio_interaction': age_ratio_interaction,
        }

        return features

    def predict_aki(self, mrn, current_time):
        '''Predict AKI using the pre-trained model.'''
        # Extract features
        features = self.extract_features(mrn, current_time)
        if features is None:
            print(f"Cannot extract features for MRN {mrn}.")
            return None

        feature_order = [
            # Basic demographics
            'age', 'sex', 'is_child',
            # Core creatinine values
            'c1', 'rv1', 'rv2',
            # Core ratios
            'ratio_rv1', 'ratio_rv2', 'higher_ratio',
            # AKI algorithm thresholds
            'aki_stage_ratio', 'ratio_ge_15', 'ratio_ge_20', 'ratio_ge_30',
            # D value features
            'd', 'd_above_26',
            # Absolute value thresholds
            'c1_above_354',
            # 7-day increase features
            'increase_7d', 'increase_26_in_7d',
            # Temporal features
            'num_measurements_7d', 'num_measurements_48h', 'num_measurements_365d',
            'has_history_8_365d', 'days_since_prev',
            # Statistical features
            'max_7d', 'min_7d', 'range_7d', 'std_7d', 'mean_7d', 'mean_365d', 'cv_7d',
            # Trend features
            'trend_long', 'rate_of_change', 'delta_from_rv2',
            # Interaction features
            'aki_combined_risk', 'age_ratio_interaction',
        ]

        # Transform features into DataFrame
        X = pd.DataFrame([features], columns=feature_order)

        y_prob = self.model.predict_proba(X)[0][1]
        threshold = 0.4
        has_aki = y_prob >= threshold

        if has_aki:
            print(f"AKI detected for MRN {mrn} with probability {y_prob:.4f}.")

        return has_aki
            








            