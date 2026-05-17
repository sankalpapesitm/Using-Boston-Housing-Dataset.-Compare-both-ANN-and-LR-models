# ============================================================================
# IMPORTS
# ============================================================================
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os, json, warnings, time, sys

warnings.filterwarnings('ignore')

# TensorFlow Optimization (optional)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    tf.config.threading.set_inter_op_parallelism_threads(4)
    tf.config.threading.set_intra_op_parallelism_threads(4)
except ImportError:
    print("Warning: TensorFlow not available, using Keras backend")

# Sklearn
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# ============================================================================
# CONFIG
# ============================================================================
SEED = 7
TEST_SIZE = 0.2

# 🔥 FULL MODE SETTINGS (Always)
NUM_FOLDS = 2
ANN_EPOCHS = 50
ANN_BATCH_SIZE = 32
ANN_PATIENCE = 10

np.random.seed(SEED)

print(f"MODE: FULL")
print(f"Epochs: {ANN_EPOCHS}, Batch: {ANN_BATCH_SIZE}")

try:
    # ============================================================================
    # LOAD DATA
    # ============================================================================
    names = ['CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT','MEDV']
    dataset = pd.read_csv('housing.csv', delim_whitespace=True, names=names)

    X = dataset.values[:, 0:13]
    Y = dataset.values[:, 13]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=TEST_SIZE, random_state=SEED
    )

    # Scaling
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ============================================================================
    # LINEAR REGRESSION
    # ============================================================================
    print("\nTraining Linear Regression...")
    lr = Ridge(alpha=1.0)
    lr.fit(X_train, Y_train)

    Y_pred_lr = lr.predict(X_test)

    mse_lr = mean_squared_error(Y_test, Y_pred_lr)
    mae_lr = mean_absolute_error(Y_test, Y_pred_lr)
    rmse_lr = np.sqrt(mse_lr)
    r2_lr = r2_score(Y_test, Y_pred_lr)

    # Parallel CV
    kfold = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)

    cv_lr = cross_val_score(
        lr, X_train, Y_train,
        cv=kfold,
        scoring='neg_mean_squared_error',
        n_jobs=-1
    )

    cv_rmse_lr = np.sqrt(-cv_lr)

    # ============================================================================
    # ANN MODEL
    # ============================================================================
    print("\nTraining ANN...")
    ann = MLPRegressor(
        hidden_layer_sizes=(64, 32, 16),
        activation='relu',
        solver='adam',
        max_iter=ANN_EPOCHS,
        batch_size=ANN_BATCH_SIZE,
        early_stopping=True,
        validation_fraction=0.2,
        n_iter_no_change=ANN_PATIENCE,
        random_state=SEED,
        verbose=0
    )

    ann.fit(X_train, Y_train)
    
    # Store training history for plotting
    history_loss = ann.loss_curve_

    Y_pred_ann = ann.predict(X_test)

    mse_ann = mean_squared_error(Y_test, Y_pred_ann)
    mae_ann = mean_absolute_error(Y_test, Y_pred_ann)
    rmse_ann = np.sqrt(mse_ann)
    r2_ann = r2_score(Y_test, Y_pred_ann)

    # ============================================================================
    # ANN CROSS VALIDATION
    # ============================================================================
    print("Running ANN CV...")
    cv_rmse_ann = []

    for train_idx, val_idx in kfold.split(X_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = Y_train[train_idx], Y_train[val_idx]

        model = MLPRegressor(
            hidden_layer_sizes=(64, 32, 16),
            activation='relu',
            solver='adam',
            max_iter=ANN_EPOCHS,
            batch_size=ANN_BATCH_SIZE,
            early_stopping=True,
            validation_fraction=0.2,
            n_iter_no_change=ANN_PATIENCE,
            random_state=SEED,
            verbose=0
        )
        model.fit(X_tr, y_tr)

        pred = model.predict(X_val)
        cv_rmse_ann.append(np.sqrt(mean_squared_error(y_val, pred)))

    cv_rmse_ann = np.array(cv_rmse_ann)

    # ============================================================================
    # RESULTS
    # ============================================================================
    print("\n========== RESULTS ==========")
    print(f"LR RMSE: {rmse_lr:.4f} | R2: {r2_lr:.4f}")
    print(f"ANN RMSE: {rmse_ann:.4f} | R2: {r2_ann:.4f}")

    winner_test = "ANN" if rmse_ann < rmse_lr else "Linear Regression"
    print(f"\n🏆 Winner (by test RMSE): {winner_test}")

    # CV Analysis
    cv_stable = "ANN" if np.std(cv_rmse_ann) < np.std(cv_rmse_lr) else "Linear Regression"
    overfitting_gap_lr = np.mean(cv_rmse_lr) - rmse_lr
    overfitting_gap_ann = np.mean(cv_rmse_ann) - rmse_ann
    winner_overfitting = "ANN" if abs(overfitting_gap_ann) < abs(overfitting_gap_lr) else "Linear Regression"

    # ============================================================================
    # SAVE DASHBOARD DATA
    # ============================================================================
    data = {
        "dataset": {
            "rows": len(dataset),
            "columns": dataset.shape[1],
            "features": X.shape[1],
            "train_size": len(X_train),
            "test_size": len(X_test)
        },
        "linear_regression": {
            "test": {
                "mse": float(mse_lr),
                "rmse": float(rmse_lr),
                "mae": float(mae_lr),
                "r2": float(r2_lr)
            },
            "cv": {
                "mean_rmse": float(np.mean(cv_rmse_lr)),
                "std_rmse": float(np.std(cv_rmse_lr))
            }
        },
        "ann": {
            "test": {
                "mse": float(mse_ann),
                "rmse": float(rmse_ann),
                "mae": float(mae_ann),
                "r2": float(r2_ann)
            },
            "cv": {
                "mean_rmse": float(np.mean(cv_rmse_ann)),
                "std_rmse": float(np.std(cv_rmse_ann))
            }
        },
        "comparison": {
            "winner_test_rmse": winner_test,
            "winner_cv_stability": cv_stable,
            "winner_overfitting_gap": winner_overfitting
        },
        "plots": {
            "predictions": "model_comparison_predictions.png",
            "cv": "cv_comparison.png",
            "metrics": "metrics_comparison.png",
            "training_history": "ann_training_history.png"
        }
    }

    with open("dashboard_data.json", "w") as f:
        json.dump(data, f, indent=2)

    print("Saved dashboard_data.json")

    # ============================================================================
    # PLOT: Actual vs Predicted + Residuals
    # ============================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Actual vs Predicted
    axes[0].scatter(Y_test, Y_pred_lr, alpha=0.6, s=50, label="Linear Regression")
    axes[0].scatter(Y_test, Y_pred_ann, alpha=0.6, s=50, label="ANN")
    axes[0].plot([Y_test.min(), Y_test.max()], [Y_test.min(), Y_test.max()], 'k--', lw=2, label="Perfect")
    axes[0].set_xlabel("Actual Prices")
    axes[0].set_ylabel("Predicted Prices")
    axes[0].set_title("Actual vs Predicted Prices")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Right: Residuals
    residuals_lr = Y_test - Y_pred_lr
    residuals_ann = Y_test - Y_pred_ann
    axes[1].scatter(Y_pred_lr, residuals_lr, alpha=0.6, s=50, label="Linear Regression")
    axes[1].scatter(Y_pred_ann, residuals_ann, alpha=0.6, s=50, label="ANN")
    axes[1].axhline(y=0, color='k', linestyle='--', lw=2)
    axes[1].set_xlabel("Predicted Prices")
    axes[1].set_ylabel("Residuals")
    axes[1].set_title("Residual Plot")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("model_comparison_predictions.png", dpi=100, bbox_inches='tight')
    plt.close()
    print("Saved model_comparison_predictions.png")

    # ============================================================================
    # PLOT: Cross-Validation Comparison
    # ============================================================================
    fig, ax = plt.subplots(figsize=(10, 6))

    x_pos = np.arange(2)
    means = [np.mean(cv_rmse_lr), np.mean(cv_rmse_ann)]
    stds = [np.std(cv_rmse_lr), np.std(cv_rmse_ann)]

    bars = ax.bar(x_pos, means, yerr=stds, capsize=10, alpha=0.7, 
                  color=['#1f77b4', '#ff7f0e'], edgecolor='black', linewidth=1.5)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title("Cross-Validation RMSE Comparison (Mean ± Std)", fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["Linear Regression", "ANN"], fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for i, (bar, mean, std) in enumerate(zip(bars, means, stds)):
        ax.text(bar.get_x() + bar.get_width()/2, mean + std + 0.2, 
                f'{mean:.2f}±{std:.2f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig("cv_comparison.png", dpi=100, bbox_inches='tight')
    plt.close()
    print("Saved cv_comparison.png")

    # ============================================================================
    # PLOT: Metrics Comparison
    # ============================================================================
    fig, ax = plt.subplots(figsize=(12, 6))

    metrics = ["MSE", "RMSE", "MAE", "R²"]
    lr_values = [mse_lr, rmse_lr, mae_lr, r2_lr]
    ann_values = [mse_ann, rmse_ann, mae_ann, r2_ann]

    x_pos = np.arange(len(metrics))
    width = 0.35

    bars1 = ax.bar(x_pos - width/2, lr_values, width, label='Linear Regression', 
                   alpha=0.8, color='#1f77b4', edgecolor='black', linewidth=1)
    bars2 = ax.bar(x_pos + width/2, ann_values, width, label='ANN', 
                   alpha=0.8, color='#ff7f0e', edgecolor='black', linewidth=1)

    ax.set_ylabel("Value", fontsize=12)
    ax.set_title("Metrics Comparison", fontsize=14)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig("metrics_comparison.png", dpi=100, bbox_inches='tight')
    plt.close()
    print("Saved metrics_comparison.png")

    # ============================================================================
    # PLOT: ANN Training History
    # ============================================================================
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(history_loss, label='Training Loss', linewidth=2, marker='o')
    ax.set_xlabel("Iteration", fontsize=12)
    ax.set_ylabel("Loss (MSE)", fontsize=12)
    ax.set_title("ANN Training History", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("ann_training_history.png", dpi=100, bbox_inches='tight')
    plt.close()
    print("Saved ann_training_history.png")

    # ============================================================================
    # SUCCESS
    # ============================================================================
    print("\n✅ Analysis completed successfully!", flush=True)

except Exception as e:
    error_msg = str(e)
    print(f"\n❌ Error occurred: {error_msg}", flush=True)
    import traceback
    traceback.print_exc(file=__import__('sys').stdout)
    sys.stdout.flush()

finally:
    sys.exit(0)