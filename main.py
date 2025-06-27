"""
main.py

Performs Gaussian Process modelling and cross-validation on bioprocess data.
Edit the config variables and run to generate output plots.
"""

import pandas as pd

# ============================================================ 
# CONFIG VARIABLES 
# ============================================================ 

# Raw data path
data_path = "data/bioprocess_data.xlsx" 

# Plot/output path
plots_path = "plots"  

# GP control variables
u_inputs = ['feed_conc(mmol/L)', 'volume(L)']  

# GP states
x_states = ['S', 'X'] 

# Learning rate for GP optimiser (JAX Adam) 
learning_rate = 1e-2  

# Initial guess for GP hyperparameters: [log_lengthscale, log_variance]
initial_guess = [0.0, 0.0]

# Manual imputation values based on understanding
impute_S_dict = {
    'process_1': pd.DataFrame([{'time': 84, 'S': 0.03}, {'time': 96, 'S': 0.02}, {'time': 108, 'S': 0.01}]),
    'process_2': pd.DataFrame([{'time': 60, 'S': 0.06}, {'time': 72, 'S': 0.05}, {'time': 96, 'S': 0.04}, {'time': 108, 'S': 0.04}]),
    'process_4': pd.DataFrame([{'time': 84, 'S': 0.1}, {'time': 108, 'S': 0.02}])
}


# ============================================================ 
# DATA PROCESSING
# ============================================================

from utils.data_preprocessing import load_and_process_data, plot_imputed_S_and_X

SX_dic, df_gp = load_and_process_data(data_path, impute_S_dict)
process_ids = list(SX_dic.keys())

# Plot state trajectories with imputed values 
plot_imputed_S_and_X(plots_path, SX_dic)


# ============================================================ 
# MODEL TRAINING
# ============================================================

from utils.model_gp import initialise_gp_optimiser, cv_results, predict_untuned
from utils.all_data_training import alldata_train_results, plot_gp_predictions
from utils.cv_plots import (
    plot_cv_rmse,
    plot_cv_predictions,
    plot_val_loss_history,
    plot_cv_rmse_comparison
)

# Initialise JAX optimiser and variables
initialise_gp_optimiser(learning_rate, initial_guess)


# --------------------- Cross-validation ---------------------
df_cv, val_loss_history, all_test_preds, all_test_stds, all_test_trues, all_test_times = cv_results(
    df_gp, SX_dic, u_inputs, x_states
)

# Plot RMSE
plot_cv_rmse(plots_path, df_cv)

# Plot predictions for test processes
plot_cv_predictions(plots_path, process_ids, all_test_preds, all_test_stds, all_test_trues, all_test_times, SX_dic)

# Plot validation loss history
plot_val_loss_history(plots_path, val_loss_history, process_ids)


# -------------- Untuned Performance Comparison --------------
df_cv_untuned = predict_untuned(df_gp, SX_dic, u_inputs, x_states)
df_cv_combined = df_cv.copy()
df_cv_combined['S_untuned'] = df_cv_untuned['S']
df_cv_combined['X_untuned'] = df_cv_untuned['X']
plot_cv_rmse_comparison(plots_path, df_cv_combined)


# ------------- Final Model Training on All Data -------------
results = alldata_train_results(df_gp, process_ids, u_inputs, x_states)
plot_gp_predictions(plots_path, results, SX_dic)