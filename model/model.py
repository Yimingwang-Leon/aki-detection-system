#!/usr/bin/env python3

import argparse
import csv
import random
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import fbeta_score
from sklearn.neural_network import MLPClassifier
from sklearn.impute import SimpleImputer
import joblib



def preprocessing(df):
    '''
    Feature engineering function.
    For each row, reconstruct the historical data with all available creatinine date and result columns.
    Create features inspired from NHS England AKI algorithm (NHS/PSA/D/2014/010)

    Args:
        df (pd.DataFrame) : raw input dataframe

    Returns:
        pd.DataFrame : feature matrix suitable for machine learning models

    '''
    feature_list = []

    # Collect all creatinine date and result columns in time order
    date_cols = sorted([c for c in df.columns if "creatinine_date_" in c])
    res_cols = sorted([c for c in df.columns if "creatinine_result_" in c])

    # Process each patient row independently
    for _, row in df.iterrows():
        history = []

        # Build history with exist timestamp and value
        for d_c, r_c in zip(date_cols, res_cols):
            if pd.notna(row[d_c]) and pd.notna(row[r_c]):
                history.append({"dt" : pd.to_datetime(row[d_c]), 'val' : float(row[r_c])})

        # Sort measurements by time
        history = sorted(history, key=lambda x: x['dt'])

        # Most recent measurement
        latest = history[-1]
        c1 = latest['val']
        t_now = latest['dt']

        # Time boundaries
        t_7d = t_now - pd.Timedelta(days=7)
        t_8d = t_now - pd.Timedelta(days=8)
        t_365d = t_now - pd.Timedelta(days=365)
        t_48h = t_now - pd.Timedelta(hours=48)

        # Values within different time windows
        vals_7d = [h['val'] for h in history if h['dt'] >= t_7d]
        vals_48h = [h['val'] for h in history if h['dt'] >= t_48h]
        vals_8_365d = [h['val'] for h in history if t_365d <= h['dt'] <= t_8d]
        vals_365d = [h['val'] for h in history if h['dt'] >= t_365d]

        # RV1: minimum creatinine value in the last 7 days
        rv1 = min(vals_7d) if vals_7d else c1

        # RV2: median creatinine value between 8 and 365 days ago
        rv2 = np.median(vals_8_365d) if vals_8_365d else c1

        # Calculate ratios
        ratio_rv1 = c1 / rv1 if rv1 > 0 else 1.0
        ratio_rv2 = c1 / rv2 if rv2 > 0 else 1.0

        # Higher RV ratio (key decision point in algorithm)
        higher_ratio = max(ratio_rv1, ratio_rv2)

        # D: absolute increase in creatinine over the last 48 hours
        min_48h = min(vals_48h) if vals_48h else c1
        d = c1 - min_48h

        # ===== NEW FEATURES BASED ON AKI ALGORITHM =====

        # AKI stage based on higher ratio (algorithm decision thresholds)
        if higher_ratio >= 3.0:
            aki_stage_ratio = 3
        elif higher_ratio >= 2.0:
            aki_stage_ratio = 2
        elif higher_ratio >= 1.5:
            aki_stage_ratio = 1
        else:
            aki_stage_ratio = 0

        # Binary threshold features from algorithm
        ratio_ge_15 = 1 if higher_ratio >= 1.5 else 0
        ratio_ge_20 = 1 if higher_ratio >= 2.0 else 0
        ratio_ge_30 = 1 if higher_ratio >= 3.0 else 0

        # D > 26 μmol/L threshold (key algorithm decision point)
        d_above_26 = 1 if d > 26 else 0

        # C1 > 354 μmol/L (absolute high creatinine threshold for adults)
        c1_above_354 = 1 if c1 > 354 else 0

        # Age-related feature (children have different criteria)
        is_child = 1 if row['age'] < 18 else 0

        # Increase > 26 μmol/L within 7 days
        min_7d = min(vals_7d) if vals_7d else c1
        increase_7d = c1 - min_7d
        increase_26_in_7d = 1 if increase_7d > 26 else 0

        # ===== TEMPORAL AND TREND FEATURES =====

        # Number of measurements in different time windows
        num_measurements_7d = len(vals_7d)
        num_measurements_48h = len(vals_48h)
        num_measurements_365d = len(vals_365d)
        has_history_8_365d = 1 if len(vals_8_365d) > 0 else 0

        # Days since previous measurement
        if len(history) >= 2:
            prev_measurement = history[-2]
            days_since_prev = (t_now - prev_measurement['dt']).total_seconds() / 86400
        else:
            days_since_prev = 365  # default if no previous

        # ===== STATISTICAL FEATURES =====

        # Max and range within 7 days
        max_7d = max(vals_7d) if vals_7d else c1
        range_7d = max_7d - min_7d

        # Standard deviation within 7 days (variability)
        std_7d = np.std(vals_7d) if len(vals_7d) > 1 else 0

        # Mean within different windows
        mean_7d = np.mean(vals_7d) if vals_7d else c1
        mean_365d = np.mean(vals_365d) if vals_365d else c1

        # Coefficient of variation (normalized variability)
        cv_7d = std_7d / mean_7d if mean_7d > 0 else 0

        # Trend: difference between recent and older measurements
        if vals_8_365d:
            trend_long = c1 - np.median(vals_8_365d)
        else:
            trend_long = 0

        # Rate of change (creatinine change per day over 7 days)
        if len(history) >= 2 and num_measurements_7d >= 2:
            earliest_7d = min([h for h in history if h['dt'] >= t_7d], key=lambda x: x['dt'])
            time_diff = (t_now - earliest_7d['dt']).total_seconds() / 86400
            rate_of_change = (c1 - earliest_7d['val']) / time_diff if time_diff > 0 else 0
        else:
            rate_of_change = 0

        # ===== INTERACTION FEATURES =====

        # Combined AKI risk score (based on algorithm logic)
        # Higher ratio >= 1.5 AND D > 26 within 48h suggests higher risk
        aki_combined_risk = 1 if (ratio_ge_15 == 1 or d_above_26 == 1) else 0

        # Age-adjusted ratio (elderly may have different baselines)
        age_ratio_interaction = higher_ratio * (row['age'] / 50)

        # Delta relative to baseline
        delta_from_rv2 = c1 - rv2 if rv2 > 0 else 0

        # Aggregate all engineered features into a single row
        feature_list.append({
            # Basic demographics
            'age': row['age'],
            'sex': 1 if row['sex'] == 'm' else 0,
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
        })
    return pd.DataFrame(feature_list)

def evaluation_model(y_true, y_pred):
    '''Evaluate F-3 score'''
    score = fbeta_score(y_true, y_pred, beta=3, pos_label=1)
    return score

def main():
    """
    Main training pipeline.

    Steps:
    1. Load training and test data
    2. Perform feature engineering
    3. Train a neural network classifier
    4. Generate predictions and save to CSV
    """

    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="test.csv")
    parser.add_argument("--output", default="aki.csv")
    flags = parser.parse_args()
    
    # Load training data
    train_df = pd.read_csv("training.csv")

    # Load test data
    test_df = pd.read_csv(flags.input)

    # Convert labels from {y, n} to {1, 0}
    y_train = train_df['aki'].map({"y" : 1, "n" : 0}).values

    # If test labels are present, enable local evaluation
    y_true = None
    if 'aki' in test_df.columns:
        y_true = test_df['aki'].map({"y": 1, "n": 0}).values

    # Feature extraction
    X_train = preprocessing(train_df)
    X_test = preprocessing(test_df)

    # Machine Learning pipeline
    mlp_pipeline = Pipeline([("imputer", SimpleImputer(strategy = "median")),
                             ('scaler', StandardScaler()), 
                             ('mlp', MLPClassifier(
                                 hidden_layer_sizes=(64, 32),
                                 activation='relu',
                                 max_iter=500,
                                 random_state=42,
                                 early_stopping=True,
                                 validation_fraction=0.1,
                                 n_iter_no_change=10))])
    
    # Train the model
    mlp_pipeline.fit(X_train, y_train)

    # Save the trained model
    joblib.dump(mlp_pipeline, 'aki_model.pkl')
    print("Model saved to aki_model.pkl")


    # Predict probability
    y_prob = mlp_pipeline.predict_proba(X_test)[:, 1]

    # Threshold chosen to favour recall
    threshold = 0.2
    y_pred_num = (y_prob > threshold).astype(int)

    # Optional local evaluation
    if y_true is not None:
        score = evaluation_model(y_true, y_pred_num)
        print(f"The local test F-3 score is {score}")

    # Convert numeric predictions back to required format
    y_pred = ["y" if c == 1 else "n" for c in y_pred_num]

    # Save predictions
    output_df = pd.DataFrame({'aki' : y_pred})
    output_df.to_csv(flags.output, index=False)
    
if __name__ == "__main__":
    main()