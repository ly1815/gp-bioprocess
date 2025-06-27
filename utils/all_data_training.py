import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
import seaborn as sns

import utils.model_gp as gp
from utils.data_preprocessing import construct_sequences


# Train the GP model using all data 
def train_final_gp_model(df_gp, u_inputs, x_states):
    X_raw, Y_raw = construct_sequences(df_gp, u_inputs, x_states)

    X_mean, X_std = X_raw.mean(0), X_raw.std(0)
    Y_mean, Y_std = Y_raw.mean(0), Y_raw.std(0)

    X_scaled = (X_raw - X_mean) / X_std
    Y_scaled = (Y_raw - Y_mean) / Y_std

    opt_params_dict = {}
    for idx, name in enumerate(x_states):
        opt_state = gp.opt_init(gp.init_params)
        y_train = jnp.array(Y_scaled[:, idx])
        for i in range(100):
            opt_state, _ = gp.step(i, opt_state, jnp.array(X_scaled), y_train)
        opt_params_dict[name] = gp.get_params(opt_state)
    print(opt_params_dict)
    
    return opt_params_dict, X_mean, X_std, Y_mean, Y_std, X_scaled, Y_scaled


# Generate predictions using the trained GP model
def generate_predictions(df_gp, process_ids, u_inputs, x_states, gp_params,
                         X_scaled, Y_scaled, X_mean, X_std, Y_mean, Y_std):
    results = {}
    for pid in process_ids:
        df = df_gp[df_gp['process_id'] == pid].sort_values('time').reset_index(drop=True)
        t0, y0 = df.loc[0, 'time'], df.loc[0, x_states].values.astype(float)

        X_proc, Y_proc, t_proc = [], [], []
        for j in range(1, len(df)):
            prev, curr = df.iloc[j - 1], df.iloc[j]
            X_proc.append(np.array(prev[u_inputs + x_states], dtype=float))
            Y_proc.append(curr[x_states].values.astype(float))
            t_proc.append(curr['time'])

        X_proc = (np.array(X_proc) - X_mean) / X_std
        t = np.insert(t_proc, 0, t0)

        preds = {}
        for j, name in enumerate(x_states):
            mu, var = gp.gp_predict(jnp.array(X_scaled), jnp.array(Y_scaled[:, j]),
                                 jnp.array(X_proc), gp_params[name])
            mu = np.clip(mu * Y_std[j] + Y_mean[j], a_min=0, a_max=None)
            std = np.clip(jnp.sqrt(var) * Y_std[j], a_min=0, a_max=None)
            y_true = np.array(Y_proc)[:, j]

            preds[name] = {
                'time': t,
                'true': np.insert(y_true, 0, y0[j]),
                'mean': np.insert(mu, 0, y0[j]),
                'std': np.insert(std, 0, 0)
            }
        results[pid] = preds
    return results


# Train and output the results
def alldata_train_results(df_gp, process_ids, u_inputs, x_states):
    print("Training GP model using all data...\n")
    gp_params, X_mean, X_std, Y_mean, Y_std, X_scaled, Y_scaled = train_final_gp_model(df_gp, u_inputs, x_states)
    results = generate_predictions(df_gp, process_ids, u_inputs, x_states, gp_params, X_scaled, Y_scaled, X_mean, X_std, Y_mean, Y_std)
    return results


# Plot the trained model
def plot_gp_predictions(path, results, SX_dic, x_states=['S', 'X']):
    sns.set_style("whitegrid")

    fig, axes = plt.subplots(3, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, (pid, pred) in enumerate(results.items()):
        ax = axes[i]

        # Plot measurements of S and X
        df = SX_dic[pid].sort_values('time')

        df_original = df[df['source_S'] == 'original']
        df_imputed = df[df['source_S'] == 'imputed']

        ax.scatter(df_original['time'], df_original['S'], color='b', label='S Measurement', zorder=2)
        ax.scatter(df_imputed['time'], df_imputed['S'], color='r', marker='x', s=60, label='S Measurement (Imputed)', zorder=3)

        ax.scatter(df['time'], df['X'], color='g', label='X Measurement', zorder=2)
        
        # Plot GP predictions with uncentainty
        for name in x_states:
            t = pred[name]['time']
            y = pred[name]['true']
            mu = np.clip(pred[name]['mean'], a_min=0, a_max=None)
            std = np.clip(pred[name]['std'], a_min=0, a_max=None)

            lower = np.clip(mu - 2 * std, a_min=0, a_max=None)
            upper = mu + 2 * std

            col = 'b' if name == 'S' else 'g'
            if i == 0:
                ax.plot(t, mu, f'{col}-', label=f'{name} GP mean')
                ax.fill_between(t, lower, upper, color=col, alpha=0.2, label=f'{name} ±2σ')
            else:
                ax.plot(t, mu, f'{col}-')
                ax.fill_between(t, lower, upper, color=col, alpha=0.2)

        ax.set_title(pid)
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Concentration (mmol/L)")
        ax.grid(True)

    for j in range(len(results), len(axes)):
        axes[j].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("GP model trained using all 5 datasets", fontsize=16)
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    plt.subplots_adjust(hspace=0.5)
    plt.savefig(f"{path}/fig_gp_final_predictions.png", dpi=300)
    plt.show()
