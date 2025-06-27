import pandas as pd
import numpy as np
import jax.numpy as jnp
from jax.example_libraries import optimizers
from jax.scipy.linalg import cho_solve, cho_factor
from jax import jit, value_and_grad

from utils.data_preprocessing import construct_sequences


# ----------------------- GP Functions -----------------------
# Global variables (initially None)
opt_init = None
opt_update = None
get_params = None
init_params = None

# Define and initialise the GP optimiser 
def initialise_gp_optimiser(learning_rate=1e-2, initial_guess=None):
    global opt_init, opt_update, get_params, init_params

    if initial_guess is None:
        initial_guess = [0.0, 0.0]

    opt_init, opt_update, get_params = optimizers.adam(learning_rate)
    init_params = jnp.array(initial_guess)


# Define GP kernel function, two hyperparameters: lengthscale and model variance
def rbf_kernel(X1, X2, lengthscale, variance):
    sqdist = jnp.sum(((X1 / lengthscale)[:, None, :] - (X2 / lengthscale)[None, :, :]) ** 2, axis=2)
    return variance * jnp.exp(-0.5 * sqdist)


# Negative log-likelihood loss function, takes into account measurement uncertainty
def compute_nll(params, X, y):
    log_l, log_var = params
    l, var = jnp.exp(log_l), jnp.exp(log_var)
    K = rbf_kernel(X, X, l, var) + 0.1 ** 2 * jnp.eye(X.shape[0])
    L, lower = cho_factor(K, lower=True)
    alpha = cho_solve((L, lower), y)
    log_det = 2 * jnp.sum(jnp.log(jnp.diag(L)))
    return 0.5 * y.T @ alpha + 0.5 * log_det + 0.5 * X.shape[0] * jnp.log(2 * jnp.pi)


# Minimisation of loss function through JAX autodiff
@jit
def step(i, opt_state, X, y):
    params = get_params(opt_state)
    loss, grads = value_and_grad(compute_nll)(params, X, y)
    return opt_update(i, grads, opt_state), loss


# Implement GP prediction with optimised parameters
def gp_predict(X_train, y_train, X_test, params):
    log_l, log_var = params
    l, var = jnp.exp(log_l), jnp.exp(log_var)
    noise = 0.1
    K = rbf_kernel(X_train, X_train, l, var) + noise ** 2 * jnp.eye(X_train.shape[0])
    K_s = rbf_kernel(X_train, X_test, l, var)
    K_ss = rbf_kernel(X_test, X_test, l, var)
    L, lower = cho_factor(K, lower=True)
    alpha = cho_solve((L, lower), y_train)
    mu = K_s.T @ alpha
    v = cho_solve((L, lower), K_s)
    cov = K_ss - K_s.T @ v
    return mu, jnp.diag(cov)


# --------------------- Cross-Validation ---------------------
def normalise_data(X_train_raw, Y_train_raw, X_test_raw, Y_test_raw):
    X_mean, X_std = X_train_raw.mean(0), X_train_raw.std(0)
    Y_mean, Y_std = Y_train_raw.mean(0), Y_train_raw.std(0)

    X_train = (X_train_raw - X_mean) / X_std
    Y_train = (Y_train_raw - Y_mean) / Y_std
    X_test = (X_test_raw - X_mean) / X_std
    Y_test = (Y_test_raw - Y_mean) / Y_std

    return X_train, Y_train, X_test, Y_test, X_mean, X_std, Y_mean, Y_std


# Every process dataset used for cross-validation 
def leave_one_out_cv(X_train, y_train, X_test, Y_std, Y_mean, idx):
    opt_state = opt_init(init_params)
    val_losses = []

    for i in range(300):
        opt_state, loss = step(i, opt_state, jnp.array(X_train), jnp.array(y_train))
        val_losses.append(loss)

    params = get_params(opt_state)
    mu_pred, var_pred = gp_predict(jnp.array(X_train), jnp.array(y_train), jnp.array(X_test), params)

    mu_rescaled = mu_pred * Y_std[idx] + Y_mean[idx]
    std_rescaled = jnp.sqrt(var_pred) * Y_std[idx]

    return mu_rescaled, std_rescaled, val_losses


# Run cross-validation for all processes 
def run_fold_for_pid(test_pid, df_gp, SX_dic, u_inputs, x_states):
    train_pids = [pid for pid in SX_dic if pid != test_pid]
    df_train = df_gp[df_gp['process_id'].isin(train_pids)]
    df_test = df_gp[df_gp['process_id'] == test_pid]

    X_train_raw, Y_train_raw = construct_sequences(df_train, u_inputs, x_states)
    X_test_raw, Y_test_raw = construct_sequences(df_test, u_inputs, x_states)

    X_train, Y_train, X_test, Y_test, X_mean, X_std, Y_mean, Y_std = normalise_data(
        X_train_raw, Y_train_raw, X_test_raw, Y_test_raw
    )

    fold_rmse = {}
    all_preds = np.zeros_like(Y_test_raw)
    all_stds = np.zeros_like(Y_test_raw)
    val_loss_dict = {}

    for idx, name in enumerate(x_states):
        y_train = Y_train[:, idx]
        mu_rescaled, std_rescaled, val_losses = leave_one_out_cv(
            X_train, y_train, X_test, Y_std, Y_mean, idx
        )
        y_true = Y_test_raw[:, idx]
        rmse = jnp.sqrt(jnp.mean((mu_rescaled - y_true) ** 2))

        fold_rmse[name] = float(rmse)
        val_loss_dict[name] = val_losses
        all_preds[:, idx] = mu_rescaled
        all_stds[:, idx] = std_rescaled

    # Put time = 0 data in for plotting purposes
    df0 = df_gp[df_gp['process_id'] == test_pid].sort_values('time').iloc[0]
    t0 = df0['time']
    y0 = df0[x_states].values.astype(float)

    times = df_test.sort_values('time')['time'].values[1:]
    times = np.insert(times, 0, t0)
    trues = np.insert(Y_test_raw, 0, y0, axis=0)
    preds = np.insert(all_preds, 0, y0, axis=0)
    stds = np.insert(all_stds, 0, [0, 0], axis=0)

    return {
        "process_id": test_pid,
        "rmse": fold_rmse,
        "val_losses": val_loss_dict,
        "preds": preds,
        "stds": stds,
        "trues": trues,
        "times": times,
    }


# Store all-fold cross-validation results  
def cv_results(df_gp, SX_dic, u_inputs, x_states):
    print("Leave one out cross-validation using trained GP model...\n")
    process_ids = list(SX_dic.keys())

    rmse_per_fold = []
    val_loss_history = {}
    all_test_preds = {}
    all_test_stds = {}
    all_test_trues = {}
    all_test_times = {}

    for test_pid in process_ids:
        result = run_fold_for_pid(test_pid, df_gp, SX_dic, u_inputs, x_states)

        preds_clipped = np.clip(result["preds"], a_min=0, a_max=None)
        stds_clipped = np.clip(result["stds"], a_min=0, a_max=None)

        rmse_per_fold.append({"process_id": result["process_id"], **result["rmse"]})
        val_loss_history[result["process_id"]] = result["val_losses"]
        all_test_preds[result["process_id"]] = preds_clipped
        all_test_stds[result["process_id"]] = stds_clipped
        all_test_trues[result["process_id"]] = result["trues"]
        all_test_times[result["process_id"]] = result["times"]

    return pd.DataFrame(rmse_per_fold), val_loss_history, all_test_preds, all_test_stds, all_test_trues, all_test_times 


# ------------- Compare with Untuned Performance -------------

# GP prediction with untuned parameters
def gp_untuned(X_train, y_train, X_test, Y_std, Y_mean, idx):
    mu_pred, var_pred = gp_predict(jnp.array(X_train), jnp.array(y_train), jnp.array(X_test), init_params)

    mu_rescaled = mu_pred * Y_std[idx] + Y_mean[idx]
    std_rescaled = jnp.sqrt(var_pred) * Y_std[idx]

    return mu_rescaled, std_rescaled


# Test untuned GP model on unseen test data
def run_fold_for_pid_untuned(test_pid, df_gp, SX_dic, u_inputs, x_states):
    train_pids = [pid for pid in SX_dic if pid != test_pid]
    df_train = df_gp[df_gp['process_id'].isin(train_pids)]
    df_test = df_gp[df_gp['process_id'] == test_pid]

    X_train_raw, Y_train_raw = construct_sequences(df_train, u_inputs, x_states)
    X_test_raw, Y_test_raw = construct_sequences(df_test, u_inputs, x_states)

    X_train, Y_train, X_test, Y_test, X_mean, X_std, Y_mean, Y_std = normalise_data(
        X_train_raw, Y_train_raw, X_test_raw, Y_test_raw
    )

    fold_rmse = {}
    all_preds = np.zeros_like(Y_test_raw)
    all_stds = np.zeros_like(Y_test_raw)

    for idx, name in enumerate(x_states):
        y_train = Y_train[:, idx]
        mu_rescaled, std_rescaled = gp_untuned(
            X_train, y_train, X_test, Y_std, Y_mean, idx
        )
        y_true = Y_test_raw[:, idx]
        rmse = jnp.sqrt(jnp.mean((mu_rescaled - y_true) ** 2))

        fold_rmse[name] = float(rmse)
        all_preds[:, idx] = mu_rescaled
        all_stds[:, idx] = std_rescaled

    # Put time = 0 data in for plotting purposes 
    df0 = df_gp[df_gp['process_id'] == test_pid].sort_values('time').iloc[0]
    t0 = df0['time']
    y0 = df0[x_states].values.astype(float)

    times = df_test.sort_values('time')['time'].values[1:]
    times = np.insert(times, 0, t0)
    trues = np.insert(Y_test_raw, 0, y0, axis=0)
    preds = np.insert(all_preds, 0, y0, axis=0)
    stds = np.insert(all_stds, 0, [0, 0], axis=0)

    return {
        "process_id": test_pid,
        "rmse": fold_rmse,
        "preds": preds,
        "stds": stds,
        "trues": trues,
        "times": times,
    }


# Untuned GP prediction results
def predict_untuned(df_gp, SX_dic, u_inputs, x_states):
    print("Comparing tuned/untuned GP model...\n")
    rmse_per_fold_untuned = []
    process_ids = list(SX_dic.keys())

    for test_pid in process_ids:
        result = run_fold_for_pid_untuned(test_pid, df_gp, SX_dic, u_inputs, x_states)
        rmse_per_fold_untuned.append({"process_id": result["process_id"], **result["rmse"]})

    # Combine and plot tuned vs. untuned results
    df_cv_untuned = pd.DataFrame(rmse_per_fold_untuned)

    return df_cv_untuned