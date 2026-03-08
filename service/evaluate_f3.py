#!/usr/bin/env python3
"""
Evaluate F3 score by comparing pager calls with ground truth (aki.csv)
"""

import pandas as pd
from datetime import datetime, timedelta

def parse_pager_log(log_file='pager_calls.log'):
    """Parse pager log file to get predictions"""
    predictions = set()
    try:
        with open(log_file, 'r') as f:
            for line in f:
                line = line.strip()
                if ',' in line:
                    mrn, timestamp = line.split(',', 1)
                    # Parse timestamp - handle both formats
                    try:
                        # Try YYYYMMDDHHmmss format first
                        dt = datetime.strptime(timestamp.strip(), '%Y%m%d%H%M%S')
                    except ValueError:
                        try:
                            # Try YYYY-MM-DD HH:mm:ss format
                            dt = datetime.strptime(timestamp.strip(), '%Y-%m-%d %H:%M:%S')
                        except ValueError:
                            print(f"Warning: Could not parse timestamp: {timestamp}")
                            continue
                    predictions.add((mrn.strip(), dt))
    except FileNotFoundError:
        print(f"Warning: {log_file} not found. No predictions recorded.")

    return predictions

def load_ground_truth(aki_file='aki.csv'):
    """Load ground truth AKI events from aki.csv"""
    df = pd.read_csv(aki_file)
    ground_truth = set()

    for _, row in df.iterrows():
        mrn = str(row['mrn'])
        dt = pd.to_datetime(row['date'])
        ground_truth.add((mrn, dt))

    return ground_truth

def match_predictions(predictions, ground_truth, tolerance_minutes=5):
    """
    Match predictions with ground truth allowing time tolerance.
    A prediction is considered correct if it's within tolerance_minutes of ground truth.
    """
    tp = 0  # True positives
    matched_gt = set()

    for pred_mrn, pred_time in predictions:
        for gt_mrn, gt_time in ground_truth:
            # Ensure MRNs are compared as strings
            if str(pred_mrn).strip() == str(gt_mrn).strip():
                time_diff = abs((pred_time - gt_time).total_seconds() / 60)
                if time_diff <= tolerance_minutes:
                    tp += 1
                    matched_gt.add((gt_mrn, gt_time))
                    break

    fp = len(predictions) - tp  # False positives
    fn = len(ground_truth) - len(matched_gt)  # False negatives

    return tp, fp, fn

def calculate_f3(tp, fp, fn):
    """Calculate F3 score (beta=3, emphasizes recall)"""
    if tp + fp == 0:
        precision = 0
    else:
        precision = tp / (tp + fp)

    if tp + fn == 0:
        recall = 0
    else:
        recall = tp / (tp + fn)

    if precision == 0 and recall == 0:
        return 0

    beta = 3
    f3 = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall)
    return f3

def main():
    print("="*60)
    print("F3 Score Evaluation for AKI Detection")
    print("="*60)

    # Load data
    predictions = parse_pager_log('pager_calls.log')
    ground_truth = load_ground_truth('aki.csv')

    print(f"\nPredictions: {len(predictions)}")
    print(f"Ground truth: {len(ground_truth)}")

    # Match and calculate
    tp, fp, fn = match_predictions(predictions, ground_truth, tolerance_minutes=5)

    # Calculate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f3 = calculate_f3(tp, fp, fn)

    # Display results
    print("\n" + "="*60)
    print("Results:")
    print("="*60)
    print(f"True Positives (TP):  {tp}")
    print(f"False Positives (FP): {fp}")
    print(f"False Negatives (FN): {fn}")
    print(f"\nPrecision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"\nF3 Score:  {f3:.4f} ({f3*100:.2f}%)")
    print("="*60)

    if f3 >= 0.97:
        print("✓ F3 score meets requirement (>= 97%)")
    else:
        print(f"✗ F3 score below requirement. Need {0.97-f3:.4f} more.")
        print("\nSuggestions:")
        if recall < precision:
            print("- Recall is low. Try LOWERING threshold (e.g., 0.15 → 0.12)")
        else:
            print("- Precision is low. Try RAISING threshold (e.g., 0.15 → 0.18)")

if __name__ == '__main__':
    main()
