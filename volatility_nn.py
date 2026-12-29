"""PART 6 - the Part 5 volatility problem solved with a small PyTorch network.

The training loop is written by hand (no Lightning, no skorch) so that every
step is visible. Same target, same 31 features, same 12 walk-forward folds and
the same 4-row purge as Part 5. Nothing is tuned. No MT5.

TARGET (as in Part 5)
    y = log( (highest high - lowest low of candles t+1..t+4) / close[t] )

STRONGER BASELINE (new in Part 6)
    combined = rolling_mean + (hour-of-day mean of y - overall mean of y)
    Both means come from the training rows of the fold only.

NETWORK (fixed)
    31 inputs -> Linear 32 -> ReLU -> Dropout 0.1 -> Linear 16 -> ReLU -> Linear 1
    Loss MSE. Adam, lr 0.001, weight_decay 0.0001. Batch size 256. Max 50 epochs.
    Early stopping: stop after 5 epochs without a better validation loss, then
    restore the best weights.
    Seeds 42, 43, 44; "nn_avg" is the average of the three predictions.

HOW ONE FOLD'S TRAINING WINDOW IS SPLIT (in time order)
    [ fit part ............................ ][4 rows purged][ validation: last 10% ]
    The scaler and the weights only ever see the fit part. The validation part
    only decides when to stop. The test block is used once, for the final score.

CHOICES THE BRIEF LEFT OPEN (all fixed before the first run)
    * The target is standardised too, with the mean and standard deviation of
      the fit part. y is about -5.3 on average; an untouched network starts near
      0 and would spend its first epochs only learning that offset. Predictions
      are converted back to log units before any score is computed. The loss is
      therefore in standardised units: 1.0 = as bad as always predicting the
      fit-part mean.
    * The pass rule is applied to nn_avg; every seed is also reported.
    * Ridge, gradient boosting and the four Part 5 baselines are NOT refitted:
      their predictions are read from data/oos_vol_predictions.csv (Part 5).

IMPORTANT: predicting volatility says nothing about direction. It is not a
trading signal by itself.
"""
import copy
import time as clock
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset

from calendar_check import load_high_impact_times
from volatility import (
    BLOCK_MONTHS,
    CLEAN_FILE,
    DATA_DIR,
    FIRST_TEST_START,
    N_GROUPS,
    PURGE,
    RECENT_FOLD,
    bucket_table,
    build_dataset,
    score,
    section,
)

# --- Fixed settings (from the brief) ---------------------------------------
SEEDS = [42, 43, 44]
BATCH_SIZE = 256
MAX_EPOCHS = 50
PATIENCE = 5             # epochs without improvement before stopping
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
DROPOUT = 0.1
VALIDATION_SHARE = 0.10  # last 10% of the fold's training window

NN_SEEDS = [f"nn_seed{seed}" for seed in SEEDS]
NN = "nn_avg"
NETWORKS = NN_SEEDS + [NN]
PART5_BASELINES = ["persistence", "rolling_mean", "hour_mean", "train_mean"]
NAIVE = PART5_BASELINES + ["combined"]            # all naive baselines
REPORTED = NETWORKS + ["gradient_boosting", "ridge", "rolling_mean", "combined"]
CONTENDERS = NETWORKS + ["gradient_boosting", "ridge"]

PART5_FILE = DATA_DIR / "oos_vol_predictions.csv"

# One CPU thread: slower, but the same seed gives the same numbers every run.
torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# The PyTorch pieces
# ---------------------------------------------------------------------------
class CandleDataset(Dataset):
    """A Dataset tells PyTorch two things: how many rows there are, and how to
    fetch row number i. Here one row = (31 features, 1 target)."""

    def __init__(self, features, target):
        # Tensors are PyTorch's arrays. float32 is the standard number type.
        self.features = torch.tensor(features, dtype=torch.float32)
        self.target = torch.tensor(target, dtype=torch.float32)

    def __len__(self):
        return len(self.target)

    def __getitem__(self, i):
        return self.features[i], self.target[i]


def make_network(n_inputs):
    """31 inputs -> 32 -> 16 -> 1. Each Linear layer is weights * inputs + bias."""
    return nn.Sequential(
        nn.Linear(n_inputs, 32),
        nn.ReLU(),              # keeps positive values, turns negative ones into 0
        nn.Dropout(DROPOUT),    # in training mode, switches 10% of the units off at random
        nn.Linear(32, 16),
        nn.ReLU(),
        nn.Linear(16, 1),       # one output number: the predicted (standardised) y
    )


def train_network(x_fit, y_fit, x_val, y_val, seed):
    """Train one network. Returns (model with the best weights, loss history).

    x_fit / y_fit : the rows the weights learn from
    x_val / y_val : later rows, used only to decide when to stop
    """
    # The seed fixes the random starting weights and which units dropout turns off.
    torch.manual_seed(seed)

    # --- Dataset: wraps the arrays so PyTorch can fetch single rows ---------
    fit_set = CandleDataset(x_fit, y_fit)
    val_set = CandleDataset(x_val, y_val)

    # --- DataLoader: hands out the rows in batches of 256 -------------------
    # shuffle=True ONLY for the fit set: every epoch sees the rows in a new
    # random order, so the batches differ from epoch to epoch.
    # The validation set is never shuffled; it is only measured.
    shuffle_generator = torch.Generator().manual_seed(seed)
    fit_loader = DataLoader(fit_set, batch_size=BATCH_SIZE, shuffle=True, generator=shuffle_generator)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    model = make_network(x_fit.shape[1])
    loss_function = nn.MSELoss()   # mean of (prediction - target)^2
    # Adam decides how far to move each weight. weight_decay pulls the weights
    # gently towards 0, which discourages memorising the training rows.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    best_val_loss = float("inf")
    best_weights = None
    epochs_without_improvement = 0
    history = []

    # One epoch = one full pass over the fit rows.
    for epoch in range(1, MAX_EPOCHS + 1):
        # ------------------------------ TRAINING ------------------------------
        # model.train(): training mode. Dropout is ON.
        model.train()
        loss_sum, rows_seen = 0.0, 0
        for features_batch, target_batch in fit_loader:
            # Forward pass: push the batch through the network.
            prediction = model(features_batch).squeeze(1)    # shape (batch, 1) -> (batch,)
            # Loss: one number that says how wrong this batch's predictions are.
            loss = loss_function(prediction, target_batch)
            # optimizer.zero_grad(): erase the gradients of the previous batch.
            # PyTorch ADDS new gradients to old ones unless they are cleared.
            optimizer.zero_grad()
            # loss.backward(): backpropagation. For every weight, work out how
            # the loss would change if that weight changed a little (its gradient).
            loss.backward()
            # optimizer.step(): move every weight a small step in the direction
            # that lowers the loss.
            optimizer.step()

            loss_sum += loss.item() * len(target_batch)
            rows_seen += len(target_batch)
        train_loss = loss_sum / rows_seen

        # ----------------------------- VALIDATION -----------------------------
        # model.eval(): evaluation mode. Dropout is OFF, all units are used.
        model.eval()
        loss_sum, rows_seen = 0.0, 0
        # torch.no_grad(): no gradients are tracked, so nothing can be learned
        # from the validation rows. It is also faster.
        with torch.no_grad():
            for features_batch, target_batch in val_loader:
                prediction = model(features_batch).squeeze(1)
                loss = loss_function(prediction, target_batch)
                loss_sum += loss.item() * len(target_batch)
                rows_seen += len(target_batch)
        val_loss = loss_sum / rows_seen

        # --------------------- SAVE THE BEST WEIGHTS / STOP ---------------------
        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            # state_dict() = all weights and biases. deepcopy keeps a snapshot
            # that later training steps cannot change.
            best_weights = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "is_best": False})

        # Early stopping: 5 epochs in a row without a better validation loss.
        if epochs_without_improvement >= PATIENCE:
            break

    # Restore the best weights: the model goes back to its best epoch, not its last.
    model.load_state_dict(best_weights)
    best_epoch = int(np.argmin([h["val_loss"] for h in history])) + 1
    history[best_epoch - 1]["is_best"] = True
    return model, history


def predict(model, x):
    """Predictions for the rows in x (evaluation mode, no gradients)."""
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32)).squeeze(1).numpy()


def fit_one_network(train, test, features, seed, y_train=None):
    """Split the fold's training window, scale, train, predict.

    y_train lets the shuffled-target check pass in a scrambled target.
    Returns (dict of predictions in log units, info row, loss history).
    """
    y_all = train["y"].to_numpy() if y_train is None else y_train
    x_all = train[features].to_numpy(dtype=float)

    # Validation = the LAST 10% of the training window. The fit part stops
    # 4 rows earlier (purge), because a target looks 4 candles ahead.
    n_val = int(len(train) * VALIDATION_SHARE)
    n_fit = len(train) - n_val - PURGE
    x_fit, y_fit = x_all[:n_fit], y_all[:n_fit]
    x_val, y_val = x_all[-n_val:], y_all[-n_val:]
    x_test = test[features].to_numpy(dtype=float)

    # Scaler fitted on the fit part ONLY, then applied to validation and test.
    scaler = StandardScaler().fit(x_fit)
    # The target is standardised with the fit part's mean and std as well.
    y_mean, y_std = y_fit.mean(), y_fit.std()

    def scale_y(y):
        return (y - y_mean) / y_std

    model, history = train_network(
        scaler.transform(x_fit), scale_y(y_fit), scaler.transform(x_val), scale_y(y_val), seed
    )

    def predict_log_units(x):
        return predict(model, scaler.transform(x)) * y_std + y_mean   # back to log units

    predictions = {"fit": predict_log_units(x_fit), "val": predict_log_units(x_val), "test": predict_log_units(x_test)}
    best = next(h for h in history if h["is_best"])
    info = {
        "seed": seed,
        "n_fit": n_fit,
        "n_val": n_val,
        "n_test": len(test),
        "epochs_run": len(history),
        "best_epoch": best["epoch"],
        "stopped_early": len(history) < MAX_EPOCHS,
        "best_val_loss": best["val_loss"],
        "train_loss_at_best": best["train_loss"],
        "train_mae": np.abs(y_fit - predictions["fit"]).mean(),
        "val_mae": np.abs(y_val - predictions["val"]).mean(),
        "test_mae": np.abs(test["y"].to_numpy() - predictions["test"]).mean(),
    }
    return predictions, info, history


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def run_walk_forward(data, features, part5):
    starts = pd.date_range(FIRST_TEST_START, data["time"].iloc[-1], freq=f"{BLOCK_MONTHS}MS")
    frames, infos, histories = [], [], []
    last = None

    for fold, start in enumerate(starts, start=1):
        end = start + pd.DateOffset(months=BLOCK_MONTHS)
        train = data[data["time"] < start].iloc[:-PURGE]      # same purge as Part 5
        test = data[(data["time"] >= start) & (data["time"] < end)]

        # --- Combined baseline: both means from this fold's training rows ----
        overall_mean = train["y"].mean()
        hour_means = train.groupby(train["time"].dt.hour)["y"].mean()
        hour_effect = test["time"].dt.hour.map(hour_means).fillna(overall_mean).to_numpy() - overall_mean
        combined = test["rolling_mean"].to_numpy() + hour_effect

        frame = pd.DataFrame(
            {
                "time": test["time"].to_numpy(),
                "fold": fold,
                "y": test["y"].to_numpy(),
                "future_range_usd": test["future_range_usd"].to_numpy(),
                "combined": combined,
            }
        )

        # --- The network: three seeds ---------------------------------------
        for seed in SEEDS:
            started = clock.time()
            predictions, info, history = fit_one_network(train, test, features, seed)
            frame[f"nn_seed{seed}"] = predictions["test"]
            info = {"fold": fold, "test_start": start.date(), **info, "seconds": clock.time() - started}
            infos.append(info)
            for h in history:
                histories.append({"fold": fold, "seed": seed, **h})
            print(
                f"fold {fold:2d} ({start.date()}) seed {seed}: fit {info['n_fit']}, val {info['n_val']}, "
                f"test {info['n_test']}, epochs {info['epochs_run']:2d} (best {info['best_epoch']:2d}), "
                f"MAE train {info['train_mae']:.4f} val {info['val_mae']:.4f} test {info['test_mae']:.4f}, "
                f"{info['seconds']:.0f}s",
                flush=True,
            )
        frame[NN] = frame[NN_SEEDS].mean(axis=1)     # average of the three predictions
        frames.append(frame)
        last = (train, test, start)

    predictions = pd.concat(frames, ignore_index=True)

    # --- Part 5 predictions (ridge, gradient boosting, baselines), not refitted ---
    same_rows = len(part5) == len(predictions) and bool((part5["time"].to_numpy() == predictions["time"].to_numpy()).all())
    if not same_rows:
        raise SystemExit("STOP: the test rows do not match data/oos_vol_predictions.csv from Part 5.")
    y_difference = np.abs(part5["y"].to_numpy() - predictions["y"].to_numpy()).max()
    for name in ["ridge", "gradient_boosting"] + PART5_BASELINES:
        predictions[name] = part5[name].to_numpy()
    rolling_difference = np.abs(
        predictions["rolling_mean"].to_numpy() - data.set_index("time").loc[predictions["time"], "rolling_mean"].to_numpy()
    ).max()
    # The combined baseline must equal rolling_mean + hour_mean - train_mean of Part 5.
    combined_difference = np.abs(
        predictions["combined"] - (predictions["rolling_mean"] + predictions["hour_mean"] - predictions["train_mean"])
    ).max()
    checks = {
        "same test rows as Part 5": same_rows,
        "largest y difference vs Part 5 file": y_difference,
        "largest rolling_mean difference vs Part 5 file": rolling_difference,
        "largest combined-baseline difference vs Part 5 columns": combined_difference,
    }
    return predictions, pd.DataFrame(infos), pd.DataFrame(histories), last, checks


def fold_scores(predictions, names):
    rows = []
    for fold, group in predictions.groupby("fold"):
        for name in names:
            row = {"fold": fold, "model": name, "n_test": len(group)}
            row.update(score(group["y"], group[name], group["train_mean"]))
            rows.append(row)
    return pd.DataFrame(rows)


def pooled_table(rows, results, names):
    table = []
    for name in names:
        row = {"model": name, "n_test": len(rows)}
        row.update(score(rows["y"], rows[name], rows["train_mean"]))
        folds = results[(results["model"] == name) & (results["fold"].isin(rows["fold"].unique()))]
        row["mean_fold_mae"] = folds["mae"].mean()
        row["mean_fold_spearman"] = folds["spearman"].mean()
        table.append(row)
    return pd.DataFrame(table).set_index("model")


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
NETWORK_COLOR = "#7a4fb5"
BOOSTING_COLOR = "#d9730d"     # same colour as gradient boosting in the Part 5 chart
GREY = "#555555"


def clean_axes(ax):
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def save_loss_chart(histories, fold, start):
    """Training and validation loss per epoch for the last fold, one panel per seed."""
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(13, 5), dpi=120, sharey=True)
    for ax, seed in zip(axes, SEEDS):
        h = histories[(histories["fold"] == fold) & (histories["seed"] == seed)]
        best = h[h["is_best"]].iloc[0]
        ax.plot(h["epoch"], h["train_loss"], color=GREY, linewidth=2, linestyle="--", marker="o", markersize=4,
                label="training loss (fit part, dropout on)")
        ax.plot(h["epoch"], h["val_loss"], color=NETWORK_COLOR, linewidth=2, marker="o", markersize=4,
                label="validation loss (last 10%, dropout off)")
        ax.axvline(best["epoch"], color="#9a9a9a", linewidth=1, linestyle=":")
        ax.scatter([best["epoch"]], [best["val_loss"]], s=90, facecolors="none", edgecolors=NETWORK_COLOR, linewidths=2, zorder=5)
        # Put the note left of the point when the best epoch is near the right edge.
        near_right_edge = best["epoch"] > 0.6 * len(h)
        ax.annotate(
            f"best: epoch {int(best['epoch'])}\nval loss {best['val_loss']:.3f}",
            (best["epoch"], best["val_loss"]), textcoords="offset points",
            xytext=(-8, -30) if near_right_edge else (8, 14), ha="right" if near_right_edge else "left",
            fontsize=9, color="#222222",
        )
        ax.set_title(f"seed {seed}: ran {len(h)} epochs, weights kept from epoch {int(best['epoch'])}", loc="left", fontsize=10)
        ax.set_xlabel("Epoch")
        ax.set_xticks(range(1, len(h) + 1) if len(h) <= 12 else [1] + list(range(5, len(h) + 1, 5)))
        clean_axes(ax)
    axes[0].set_ylabel("MSE loss, standardised target\n(1.0 = always predicting the mean)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2)
    fig.suptitle(
        f"Network loss per epoch, last fold (test block from {start.date()}): training stops 5 epochs after the best validation loss",
        x=0.01, ha="left", fontsize=11,
    )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.2, wspace=0.08)
    fig.savefig(DATA_DIR / "nn_loss_curve.png")
    plt.close(fig)
    print("Saved:", DATA_DIR / "nn_loss_curve.png")


def save_mae_chart(mae, labels):
    """Per-fold MAE: network average (with the range of the 3 seeds), gradient boosting, combined baseline."""
    fig, ax = plt.subplots(figsize=(12, 5.5), dpi=120)
    x = np.arange(len(labels))
    low, high = mae[NN_SEEDS].min(axis=1).to_numpy(), mae[NN_SEEDS].max(axis=1).to_numpy()
    ax.plot(x, mae["combined"].to_numpy(), color=GREY, linewidth=2, linestyle="--", label="combined baseline (rolling mean + hour effect)")
    ax.plot(x, mae["gradient_boosting"].to_numpy(), color=BOOSTING_COLOR, linewidth=2, marker="s", markersize=6, label="gradient boosting (Part 5)")
    ax.plot(x, mae[NN].to_numpy(), color=NETWORK_COLOR, linewidth=2, marker="o", markersize=6, label="network, average of 3 seeds")
    ax.vlines(x, low, high, color=NETWORK_COLOR, linewidth=9, alpha=0.3, label="range of the 3 single seeds")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45)
    # The three lines sit between 0.30 and 0.39, so the axis is zoomed in to keep
    # them apart. It does NOT start at 0, and the title says so.
    ax.set_ylim(0.28, 0.40)
    ax.set_title("Walk-forward MAE per 6-month test block: log of the next-4-candle range\n"
                 "(lower is better; the axis is zoomed in and does not start at 0)", loc="left")
    ax.set_xlabel("Test block start")
    ax.set_ylabel("MAE (log units)")
    clean_axes(ax)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.36))
    fig.tight_layout()
    fig.savefig(DATA_DIR / "nn_vs_gb.png")
    plt.close(fig)
    print("Saved:", DATA_DIR / "nn_vs_gb.png")


# ---------------------------------------------------------------------------
def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 200)

    section("SETUP")
    print("torch version:", torch.__version__)
    print("CPU threads used by torch:", torch.get_num_threads())
    print(f"Network: 31 -> Linear 32 -> ReLU -> Dropout {DROPOUT} -> Linear 16 -> ReLU -> Linear 1")
    print(f"Loss MSE; Adam lr {LEARNING_RATE}, weight_decay {WEIGHT_DECAY}; batch {BATCH_SIZE}; "
          f"max {MAX_EPOCHS} epochs; early stopping patience {PATIENCE}; seeds {SEEDS}")
    print("Trainable weights:", sum(p.numel() for p in make_network(31).parameters()))

    section("DATASET (rebuilt with the Part 5 code)")
    candles = pd.read_csv(CLEAN_FILE, parse_dates=["time"])
    events = load_high_impact_times().to_numpy()
    data, features = build_dataset(candles, events)
    print("\nFeatures:", len(features))
    print("Rows:", len(data), "from", data["time"].iloc[0], "to", data["time"].iloc[-1])
    part5 = pd.read_csv(PART5_FILE, parse_dates=["time"])

    section("WALK-FORWARD: training the network (3 seeds per fold)")
    started = clock.time()
    predictions, infos, histories, last, checks = run_walk_forward(data, features, part5)
    print(f"\nTotal training time: {clock.time() - started:.0f} seconds for {len(infos)} networks")
    print("\nConsistency with Part 5:")
    for name, value in checks.items():
        print(f"  {name}: {value if isinstance(value, bool) else format(value, '.2e')}")

    all_names = NETWORKS + ["gradient_boosting", "ridge"] + NAIVE
    results = fold_scores(predictions, all_names)
    predictions["future_range_bps"] = np.exp(predictions["y"]) * 10000

    # --------------------------------------------------------------- per fold
    section("PER FOLD: MAE, RMSE, R2, SPEARMAN")
    for metric in ["mae", "rmse", "r2", "spearman"]:
        print(f"\nPer fold: {metric}")
        print(results.pivot(index="fold", columns="model", values=metric)[REPORTED].round(4).to_string())
    print("\nPer fold: MAE of the other naive baselines (needed for 'best naive baseline')")
    print(results.pivot(index="fold", columns="model", values="mae")[["persistence", "hour_mean", "train_mean"]].round(4).to_string())

    # ----------------------------------------------------------------- pooled
    section("POOLED RESULTS (all test predictions together)")
    pooled = pooled_table(predictions, results, all_names)
    print("All 12 folds:")
    print(pooled.round(4).to_string())
    recent = predictions[predictions["fold"] >= RECENT_FOLD]
    print("\nThe 6 folds from 2024-01:")
    print(pooled_table(recent, results, all_names).round(4).to_string())
    print("\nMAE is in log units: an MAE of m means the prediction is typically off by a factor of exp(m).")
    print(pooled["mae"].apply(np.exp).round(3).rename("typical_error_factor").to_string())

    # ------------------------------------------ train / validation / test MAE
    section("NETWORK: TRAIN, VALIDATION AND TEST MAE, AND EPOCHS USED")
    print("train_mae = fit part, val_mae = last 10% of the training window, test_mae = the test block.")
    print("All three are measured with the restored best weights, dropout off.\n")
    columns = ["fold", "test_start", "seed", "n_fit", "n_val", "n_test", "epochs_run", "best_epoch", "stopped_early",
               "train_loss_at_best", "best_val_loss", "train_mae", "val_mae", "test_mae"]
    print(infos[columns].round(4).to_string(index=False))
    per_fold = infos.groupby("fold").agg(
        epochs_run_mean=("epochs_run", "mean"), best_epoch_mean=("best_epoch", "mean"),
        train_mae=("train_mae", "mean"), val_mae=("val_mae", "mean"), test_mae=("test_mae", "mean"),
    )
    print("\nMean of the three seeds per fold:")
    print(per_fold.round(4).to_string())
    print(f"\nAll {len(infos)} runs: epochs run min {infos['epochs_run'].min()}, median {infos['epochs_run'].median():.0f}, "
          f"max {infos['epochs_run'].max()}; best epoch min {infos['best_epoch'].min()}, median {infos['best_epoch'].median():.0f}, "
          f"max {infos['best_epoch'].max()}; stopped early in {int(infos['stopped_early'].sum())} of {len(infos)} runs")
    print(f"Mean over all runs: train MAE {infos['train_mae'].mean():.4f}, validation MAE {infos['val_mae'].mean():.4f}, "
          f"test MAE {infos['test_mae'].mean():.4f}")

    # ------------------------------------------------------ folds won on MAE
    section("FOLDS WHERE A MODEL BEATS THE BEST NAIVE BASELINE OF THAT FOLD (MAE)")
    print("Naive baselines:", ", ".join(NAIVE), "\n")
    mae = results.pivot(index="fold", columns="model", values="mae")
    best = pd.DataFrame({"best_naive": mae[NAIVE].idxmin(axis=1), "best_naive_mae": mae[NAIVE].min(axis=1)})
    best["best_part5_baseline_mae"] = mae[PART5_BASELINES].min(axis=1)
    for name in [NN, "gradient_boosting", "ridge"]:
        best[f"{name}_mae"] = mae[name]
        best[f"{name}_wins"] = mae[name] < best["best_naive_mae"]
        best[f"{name}_gain_pct"] = (1 - mae[name] / best["best_naive_mae"]) * 100
    print(best.round(4).to_string())
    wins = {}
    is_recent = mae.index >= RECENT_FOLD
    print("\nFolds won against the best naive baseline (including the combined one):")
    for name in CONTENDERS:
        won = mae[name] < best["best_naive_mae"]
        wins[name] = (int(won.sum()), int(won[is_recent].sum()))
        print(f"  {name}: {wins[name][0]} of 12; from 2024-01: {wins[name][1]} of 6")
    print("\nFor comparison, against the four Part 5 baselines only (the Part 5 rule):")
    for name in CONTENDERS:
        won = mae[name] < best["best_part5_baseline_mae"]
        print(f"  {name}: {int(won.sum())} of 12; from 2024-01: {int(won[is_recent].sum())} of 6")
    print("\nHow often is the combined baseline the best naive baseline of the fold:",
          int((best["best_naive"] == "combined").sum()), "of 12")
    print("Folds won against each single naive baseline (MAE):")
    for name in [NN, "gradient_boosting", "ridge"]:
        print(f"  {name}: " + ", ".join(f"{b} {int((mae[name] < mae[b]).sum())}/12" for b in NAIVE))

    # ------------------------------------------------- network vs boosting
    section("NETWORK vs GRADIENT BOOSTING (MAE per fold)")
    versus = pd.DataFrame({"gradient_boosting": mae["gradient_boosting"]})
    for name in NETWORKS:
        versus[name] = mae[name]
    versus["nn_avg_minus_gb"] = mae[NN] - mae["gradient_boosting"]
    versus["nn_avg_minus_gb_pct"] = (mae[NN] / mae["gradient_boosting"] - 1) * 100
    versus["nn_avg_beats_gb"] = mae[NN] < mae["gradient_boosting"]
    print(versus.round(4).to_string())
    print("\nFolds where the network has a lower MAE than gradient boosting:")
    for name in NETWORKS:
        won = mae[name] < mae["gradient_boosting"]
        print(f"  {name}: {int(won.sum())} of 12; from 2024-01: {int(won[is_recent].sum())} of 6")
    won = mae[NN] < mae["ridge"]
    print(f"Folds where nn_avg has a lower MAE than ridge: {int(won.sum())} of 12; from 2024-01: {int(won[is_recent].sum())} of 6")
    blend = (predictions[NN] + predictions["gradient_boosting"]) / 2
    print(f"\nCorrelation between nn_avg and gradient boosting predictions (pooled): "
          f"{np.corrcoef(predictions[NN], predictions['gradient_boosting'])[0, 1]:.4f}")
    print("(A 50/50 blend of the two was NOT part of the brief; shown for information only, not judged: "
          f"pooled MAE {np.abs(predictions['y'] - blend).mean():.4f})")

    # ---------------------------------------------------------------- buckets
    section("BUCKET TABLE: realised future range by predicted-volatility group")
    print("Each fold's test predictions are split into 5 equal groups (1 = lowest predicted")
    print("volatility, 5 = highest), then pooled.\n")
    bucket_names = [NN, "gradient_boosting", "combined", "rolling_mean"]
    print("Mean realised future range in USD:")
    print(bucket_table(predictions, bucket_names, "future_range_usd").round(3).to_string())
    print("\nMean realised future range in basis points of the close (removes the price-level effect):")
    print(bucket_table(predictions, bucket_names, "future_range_bps").round(2).to_string())
    print(f"\nRows per group: about {len(predictions) // N_GROUPS}")

    # ------------------------------------------------------------ seed spread
    section("SPREAD BETWEEN THE THREE SEEDS")
    spread = mae[NN_SEEDS].copy()
    spread["lowest"] = mae[NN_SEEDS].min(axis=1)
    spread["highest"] = mae[NN_SEEDS].max(axis=1)
    spread["range"] = spread["highest"] - spread["lowest"]
    spread["range_pct_of_mean"] = spread["range"] / mae[NN_SEEDS].mean(axis=1) * 100
    spread["nn_avg"] = mae[NN]
    spread["avg_beats_all_3"] = mae[NN] < spread["lowest"]
    spread["gap_to_gb"] = mae[NN] - mae["gradient_boosting"]
    print("Test MAE per fold:")
    print(spread.round(4).to_string())
    print("\nPooled, per seed:")
    print(pooled.loc[NETWORKS, ["mae", "rmse", "r2", "spearman"]].round(4).to_string())
    seed_mae = pooled.loc[NN_SEEDS, "mae"]
    seed_r2 = pooled.loc[NN_SEEDS, "r2"]
    print(f"\nPooled MAE across seeds: lowest {seed_mae.min():.4f}, highest {seed_mae.max():.4f}, "
          f"range {seed_mae.max() - seed_mae.min():.4f}, standard deviation {seed_mae.std():.4f}")
    print(f"Pooled R2 across seeds:  lowest {seed_r2.min():.4f}, highest {seed_r2.max():.4f}, "
          f"range {seed_r2.max() - seed_r2.min():.4f}")
    print(f"Largest per-fold MAE range between seeds: {spread['range'].max():.4f} (fold {spread['range'].idxmax()}); "
          f"mean per-fold range {spread['range'].mean():.4f}")
    print(f"Gap between nn_avg and gradient boosting on pooled MAE: "
          f"{pooled.loc[NN, 'mae'] - pooled.loc['gradient_boosting', 'mae']:+.4f}")
    print(f"Averaging: pooled MAE of nn_avg {pooled.loc[NN, 'mae']:.4f} vs mean of the three seeds {seed_mae.mean():.4f}")
    print("Correlation between the seeds' test predictions (pooled):")
    print(predictions[NN_SEEDS].corr().round(4).to_string())
    difference = np.abs(predictions[NN_SEEDS].to_numpy()[:, :, None] - predictions[NN_SEEDS].to_numpy()[:, None, :])
    print(f"Mean absolute difference between two seeds' predictions for the same row: "
          f"{difference.sum() / (len(predictions) * 6):.4f} log units")

    # ------------------------------------------------------- shuffled targets
    section("SHUFFLED-TARGET SANITY CHECK (network, last fold, seed 42)")
    train, test, start = last
    shuffled_y = np.random.default_rng(42).permutation(train["y"].to_numpy())
    shuffled_predictions, shuffled_info, shuffled_history = fit_one_network(train, test, features, 42, y_train=shuffled_y)
    last_fold = predictions[predictions["fold"] == predictions["fold"].max()]
    shuffled_score = score(test["y"], shuffled_predictions["test"], last_fold["train_mean"])
    real_score = score(last_fold["y"], last_fold["nn_seed42"], last_fold["train_mean"])
    print(f"Test block from {start.date()}. The training targets (fit + validation part) were shuffled before training.")
    print(f"Shuffled: epochs run {shuffled_info['epochs_run']}, best epoch {shuffled_info['best_epoch']}, "
          f"best validation loss {shuffled_info['best_val_loss']:.4f}")
    print(f"Shuffled: test MAE {shuffled_score['mae']:.4f}, R2 {shuffled_score['r2']:.4f}, Spearman {shuffled_score['spearman']:.4f}")
    print(f"Real    : test MAE {real_score['mae']:.4f}, R2 {real_score['r2']:.4f}, Spearman {real_score['spearman']:.4f}")
    print("Expected for shuffled: R2 about 0 or negative.")

    # -------------------------------------------------------------- pass rule
    section("PASS RULE (same as Part 5, now including the combined baseline)")
    print("Useful only if the model beats the best naive baseline of the fold on MAE in")
    print(">= 9 of 12 folds AND in >= 4 of the 6 folds from 2024-01.\n")
    best_pooled_naive = pooled.loc[NAIVE, "mae"].idxmin()
    verdicts = []
    for name in CONTENDERS:
        rule1, rule2 = wins[name][0] >= 9, wins[name][1] >= 4
        verdicts.append(
            {
                "model": name,
                "folds_won_of_12": wins[name][0],
                "rule1_ge_9": rule1,
                "folds_won_2024_of_6": wins[name][1],
                "rule2_ge_4": rule2,
                "pooled_mae": round(pooled.loc[name, "mae"], 4),
                "best_naive_pooled_mae": round(pooled.loc[best_pooled_naive, "mae"], 4),
                "pooled_r2": round(pooled.loc[name, "r2"], 4),
                "result": "USEFUL" if (rule1 and rule2) else "no improvement over naive",
            }
        )
    print(pd.DataFrame(verdicts).to_string(index=False))
    print(f"\nBest naive baseline on pooled MAE: {best_pooled_naive}")
    print("The pass rule is applied to nn_avg; the single seeds are shown for information.")
    highest_r2 = pooled["r2"].max()
    print(f"Highest pooled R2: {highest_r2:.4f} ({pooled['r2'].idxmax()}) "
          f"({'ABOVE 0.7: treat as leakage until proven otherwise' if highest_r2 > 0.7 else 'below the 0.7 leakage alarm'})")
    fold_r2 = results.pivot(index="fold", columns="model", values="r2")[NETWORKS]
    print(f"Highest single-fold R2 of a network: {fold_r2.max().max():.4f} (fold {fold_r2.max(axis=1).idxmax()})")

    # ------------------------------------------------------------ save + charts
    section("FILES")
    out = predictions[["time", "fold", "y", "future_range_usd"] + NETWORKS + ["gradient_boosting", "ridge"] + NAIVE]
    out.to_csv(DATA_DIR / "oos_vol_predictions_nn.csv", index=False)
    print("Saved:", DATA_DIR / "oos_vol_predictions_nn.csv", f"({len(out)} rows)")
    histories.to_csv(DATA_DIR / "nn_loss_history.csv", index=False)
    print("Saved:", DATA_DIR / "nn_loss_history.csv", f"({len(histories)} rows: loss per epoch for every fold and seed)")
    last_fold_number = int(predictions["fold"].max())
    print(f"\nLoss per epoch, last fold (fold {last_fold_number}):")
    print(histories[histories["fold"] == last_fold_number].drop(columns="fold").round(4).to_string(index=False))
    save_loss_chart(histories, last_fold_number, start)
    fold_starts = infos.drop_duplicates("fold").set_index("fold")["test_start"]
    save_mae_chart(mae, [str(d) for d in fold_starts])


if __name__ == "__main__":
    main()
