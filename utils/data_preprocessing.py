import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load raw data
def load_data(file_path):
    try:
        return pd.read_excel(file_path, sheet_name=None)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        return None


# Load and process raw data using the above functions
def load_and_process_data(data_path, impute_S_dict):
    print("\nLoading and processing data...\n")

    # Load Excel data
    df = load_data(data_path)
    df_conc = df['Sheet1']
    df_feed = df['Sheet2']
    df_feed_conc = df['Sheet3']
    df_start_vol = df['Sheet4']

    # Group by process and reset index
    SX_dic = {pid: g.reset_index(drop=True) for pid, g in df_conc.groupby('process_id')}
    SX_dic = impute_S(SX_dic, impute_S_dict)

    # Preprocess feed and volume information
    df_feed = assign_feed_concentration(df_feed, df_feed_conc)
    feed_dic = {pid: g.reset_index(drop=True) for pid, g in df_feed.groupby('process_id')}
    volume_dict = calculate_volume(df_feed, df_start_vol)

    # Merge into unified DataFrame for modelling
    df_gp = merge_process_data(SX_dic, feed_dic, volume_dict)

    return SX_dic, df_gp


# Impute missing substrate values
def impute_S(SX_dic, impute_S_dict):
    for pid, df in SX_dic.items():
        df['source_S'] = 'original'
        if pid in impute_S_dict:
            for _, row in impute_S_dict[pid].iterrows():
                idx = df[df['time'] == row['time']].index
                if not idx.empty:
                    df.loc[idx, 'S'] = row['S']
                    df.loc[idx, 'source_S'] = 'imputed'
    return SX_dic


# Plot substrate trajectories with imputed values 
def plot_imputed_S_and_X(path, SX_dic):

    sns.set_style("whitegrid")
    process_ids = list(SX_dic.keys())
    n_rows, n_cols = 3, 2
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 10))
    axes = axes.flatten()

    for i, pid in enumerate(process_ids):
        ax = axes[i]
        df = SX_dic[pid].sort_values('time')

        df_original = df[df['source_S'] == 'original']
        df_imputed = df[df['source_S'] == 'imputed']

        # Plot S (blue for original, red cross for imputed)
        ax.plot(df['time'], df['S'], color='lightblue', linestyle='--', zorder=1)
        ax.scatter(df_original['time'], df_original['S'], color='b', label='S Original', zorder=2)
        ax.scatter(df_imputed['time'], df_imputed['S'], color='r', marker='x', s=60, label='S Imputed', zorder=3)

        # Plot X (green triangles)
        ax.plot(df['time'], df['X'], color='lightgreen', linestyle='--', zorder=1)
        ax.scatter(df['time'], df['X'], color='g', marker='^', label='X', zorder=2)

        ax.set_title(pid)
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Concentration (mmol/L)")
        ax.grid(True)

    for j in range(len(process_ids), len(axes)):
        axes[j].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
    fig.suptitle("Data imputation of S based on domain knowledge", fontsize=16)
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    plt.subplots_adjust(hspace=0.5)
    plt.savefig(f"{path}/fig_impute_data.png", dpi=300)
    plt.show()


# Assign feed concentration
def assign_feed_concentration(df_feed, df_feed_conc):
    feed_conc_map = {
        'feed1': df_feed_conc['S'].values[0],
        'feed2': df_feed_conc['S'].values[1]
    }
    df_feed['feed_conc(mmol/L)'] = df_feed['feed_id'].map(feed_conc_map).fillna(0)
    return df_feed


# Calculate cumulative volume
def calculate_volume(df_feed, df_start_vol):
    volume_dict = {}
    for pid, g in df_feed.groupby('process_id'):
        g = g.sort_values('time').reset_index(drop=True)
        V0 = df_start_vol[df_start_vol['process_id'] == pid]['v_reactor'].values[0]
        g['cumulative_bolus(L)'] = g['v_bolus'].cumsum()
        g['volume(L)'] = V0 + g['cumulative_bolus(L)']
        volume_dict[pid] = g
    return volume_dict


# Merge all relevant data
def merge_process_data(SX_dic, feed_dic, volume_dict):
    all_df = []
    for pid in SX_dic:
        df_SX = SX_dic[pid].copy()
        df_feed_p = feed_dic[pid].copy()
        df_vol_p = volume_dict[pid].copy()

        df_merged = pd.merge(df_SX, df_feed_p[['time', 'feed_conc(mmol/L)', 'v_bolus']], on='time', how='left')
        df_merged = pd.merge(df_merged, df_vol_p[['time', 'cumulative_bolus(L)', 'volume(L)']], on='time', how='left')

        # Fill missing values
        df_merged['feed_conc(mmol/L)'] = df_merged['feed_conc(mmol/L)'].fillna(0)
        df_merged['v_bolus'] = df_merged['v_bolus'].fillna(0)
        df_merged['cumulative_bolus(L)'] = df_merged['cumulative_bolus(L)'].ffill().fillna(0)
        df_merged['volume(L)'] = df_merged['volume(L)'].ffill().fillna(1.0)
        df_merged['process_id'] = pid

        all_df.append(df_merged)
    return pd.concat(all_df, ignore_index=True)


# Construct time-series training sequences
def construct_sequences(df, u_inputs, x_states):
    X_seq, Y_seq = [], []
    for pid in df['process_id'].unique():
        df_p = df[df['process_id'] == pid].sort_values('time').reset_index(drop=True)
        for i in range(1, len(df_p)):
            prev = df_p.iloc[i - 1]
            X_seq.append(np.array(list(prev[u_inputs]) + list(prev[x_states]), dtype=float))
            Y_seq.append(np.array(df_p.loc[i, x_states].values, dtype=float))
    return np.array(X_seq), np.array(Y_seq)


