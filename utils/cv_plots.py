import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Plot RMSE
def plot_cv_rmse(path, df_cv):
    sns.set_style("whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(df_cv['process_id'], df_cv['S'], marker='o', label='S RMSE', color='b')
    ax.plot(df_cv['process_id'], df_cv['X'], marker='s', label='X RMSE', color='g')

    ax.set_xlabel("Test Process")
    ax.set_ylabel("RMSE")
    ax.set_title("GP Cross-Validation RMSE")
    ax.grid(True)
    ax.legend()

    plt.tight_layout()
    plt.savefig(f"{path}/fig_cv_rmse.png", dpi=300)
    plt.show()


# Plot predictions for test processes
def plot_cv_predictions(path, process_ids, all_test_preds, all_test_stds, all_test_trues, all_test_times, SX_dic):
    sns.set_style("whitegrid")
    n_rows, n_cols = 3, 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 10), sharex=False)
    axes = axes.flatten()

    for i, pid in enumerate(process_ids):
        ax = axes[i]

        # Plot measurements of S and X
        df = SX_dic[pid].sort_values('time')

        df_original = df[df['source_S'] == 'original']
        df_imputed = df[df['source_S'] == 'imputed']

        ax.scatter(df_original['time'], df_original['S'], color='b', label='S Measurement', zorder=2)
        ax.scatter(df_imputed['time'], df_imputed['S'], color='r', marker='x', s=60, label='S Measurement (Imputed)', zorder=3)

        ax.scatter(df['time'], df['X'], color='g', label='X Measurement', zorder=2)

        # Plot GP predictions with uncentainty
        t_proc = all_test_times[pid]
        y_true = all_test_trues[pid]
        y_pred = all_test_preds[pid]
        y_std = all_test_stds[pid]

        # Clip lower bound to zero for S
        lower_s = np.clip(y_pred[:, 0] - 2 * y_std[:, 0], a_min=0, a_max=None)
        upper_s = y_pred[:, 0] + 2 * y_std[:, 0]

        ax.plot(t_proc, y_pred[:, 0], 'b-', label='S GP mean')
        ax.fill_between(t_proc, lower_s, upper_s, color='b', alpha=0.2, label='S ±2σ')

        # Clip lower bound to zero for X
        lower_x = np.clip(y_pred[:, 1] - 2 * y_std[:, 1], a_min=0, a_max=None)
        upper_x = y_pred[:, 1] + 2 * y_std[:, 1]

        ax.plot(t_proc, y_pred[:, 1], 'g-', label='X GP mean')
        ax.fill_between(t_proc, lower_x, upper_x, color='g', alpha=0.2, label='X ±2σ')

        ax.set_title(f"{pid}")
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Concentration (mmol/L)")
        ax.grid(True)

    for j in range(len(process_ids), len(axes)):
        axes[j].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=10)

    fig.suptitle("Cross-validation with each process as test set", fontsize=16)
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    plt.subplots_adjust(hspace=0.5)
    plt.savefig(f"{path}/fig_gp_cross_val.png", dpi=300)
    plt.show()


# Plot validation loss history
def plot_val_loss_history(path, val_loss_history, process_ids):
    sns.set_style("whitegrid")

    fig, axs = plt.subplots(2, 1, figsize=(10, 8))

    for pid in process_ids:
        axs[0].plot(val_loss_history[pid]['S'], label=pid)
        axs[1].plot(val_loss_history[pid]['X'], label=pid)

    axs[0].set_title("Validation Loss History for S")
    axs[1].set_title("Validation Loss History for X")

    for ax in axs:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Negative Log-Likelihood")
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    plt.subplots_adjust(hspace=0.5)
    plt.savefig(f"{path}/fig_val_loss_history.png", dpi=300)
    plt.show()


# Plot RMSE comparison for tuned/untuned results
def plot_cv_rmse_comparison(path, df_cv_combined):
    sns.set_style("whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(df_cv_combined['process_id'], df_cv_combined['S'],
            marker='o', label='S Tuned', color='b')
    ax.plot(df_cv_combined['process_id'], df_cv_combined['S_untuned'],
            marker='x', linestyle='--', label='S Untuned', color='b')

    ax.plot(df_cv_combined['process_id'], df_cv_combined['X'],
            marker='s', label='X Tuned', color='g')
    ax.plot(df_cv_combined['process_id'], df_cv_combined['X_untuned'],
            marker='x', linestyle='--', label='X Untuned', color='g')

    ax.set_xlabel("Test Process")
    ax.set_ylabel("RMSE")
    ax.set_title("Tuned vs Untuned GP RMSE on unseen data")
    ax.grid(True)
    ax.legend()

    plt.tight_layout()
    plt.savefig(f"{path}/fig_cv_rmse_comparison.png", dpi=300)
    plt.show()
