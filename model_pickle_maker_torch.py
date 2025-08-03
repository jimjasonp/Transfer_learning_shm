
import sys
import os

# Add the absolute path to the thesis project folder
thesis_path = os.path.abspath(r"C:\projects\thesis")
if thesis_path not in sys.path:
    sys.path.append(thesis_path)

# Now import your modules from that path
from helper_functions import y_set, X_set
from new_functions import TorchCNNClassifier,TorchCNNRegressor


from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_percentage_error
from sklearn.model_selection import KFold
from scipy.stats import pearsonr

import torch
import torch.nn as nn
import torch.nn.functional as F
from skorch import NeuralNetRegressor, NeuralNetClassifier

import pandas as pd
import numpy as np
import os
import pickle
from joblib import Parallel, delayed

# Parameters
n_points_list = [750] #[375, 460, 750]
transformation_list = ['fourier']#['none', 'fourier']
noise_levels = [0] #[2, 5, 10]

# Paths
balanced = r'C:\projects\thesis\all_datasets\Balanced_Data'
test = r'C:\projects\thesis\all_datasets\test_classification'
random = r'C:\projects\thesis\all_datasets\random_data'


def p_val(y_true, y_pred):
    return pearsonr(y_true, y_pred)[1]


def run_regression_fold(model_fn, X, X_dl, y, train_idx, test_idx, is_dl):
    model = model_fn()
    X_train = X_dl[train_idx] if is_dl else X[train_idx]
    X_test = X_dl[test_idx] if is_dl else X[test_idx]
    model.fit(X_train, y[train_idx])
    preds = model.predict(X_test)
    preds = np.asarray(preds, dtype=np.float32).squeeze()
    y_true = y[test_idx].astype(np.float32)
    mape = mean_absolute_percentage_error(y_true, preds)
    pval = p_val(y_true, preds)
    return mape, pval, preds, y_true, model



def run_classification_fold(model_fn, X, X_dl, y, train_idx, test_idx, is_dl):
    model = model_fn()
    X_train = X_dl[train_idx] if is_dl else X[train_idx]
    X_test = X_dl[test_idx] if is_dl else X[test_idx]
    model.fit(X_train, y[train_idx])
    preds = np.asarray(preds, dtype=np.float32).squeeze()
    acc = accuracy_score(y[test_idx], preds)
    f1 = f1_score(y[test_idx], preds, average='macro')
    return acc, f1, preds, y[test_idx], model


def regression_experiment_run():
    for n_points in n_points_list:
        all_results = []

        for transformation in transformation_list:
            y_random = y_set(random)['dmg']
            y_data = y_set(balanced)['dmg']

            for noise_percent in noise_levels:
                X_random = X_set(random, transformation, n_points, noise_percent=noise_percent)[0]
                X_data = X_set(balanced, transformation, n_points, noise_percent=noise_percent)[0]

                scaler = StandardScaler()
                X_data = scaler.fit_transform(X_data)
                X_random = scaler.transform(X_random)

                X = np.concatenate((X_data, X_random), axis=0)
                y = np.concatenate((y_data, y_random), axis=0)

                X_dl = np.expand_dims(X.astype(np.float32), axis=1)  # (N, 1, L)
                y = y.astype(np.float32)

                #X_dl = np.transpose(X_dl, (0, 2, 1))  # (batch, 1, timesteps) – required for PyTorch CNN

                input_shape = X.shape[1]

                model_fns = {
                    'CNN': lambda: NeuralNetRegressor(
                            module=TorchCNNRegressor,
                            module__input_shape=(input_shape, 1),
                            max_epochs=150,
                            batch_size=64,
                            optimizer=torch.optim.Adam,
                            lr = 1e-3,
                            criterion=torch.nn.L1Loss,
                            verbose=1,
                            train_split=None,
                            device='cuda' if torch.cuda.is_available() else 'cpu'
                            ),                
                }

                cv = KFold(n_splits=10, shuffle=True, random_state=1)

                for name, model_fn in model_fns.items():
                    is_dl = name in ['MLP', 'CNN', 'LSTM']
                    tasks = [
                        delayed(run_regression_fold)(model_fn, X, X_dl, y, train_idx, test_idx, is_dl)
                        for train_idx, test_idx in cv.split(X)
                    ]
                    results_fold = Parallel(n_jobs=2, backend='loky')(tasks)
                    mape_scores, pval_scores, preds_list, y_true_list, models = zip(*results_fold)

                    # Save best CNN model for transfer learning
                    if name == 'CNN':
                        best_fold = np.argmin(mape_scores)
                        best_model = models[best_fold]
                        save_path = f"saved_models/regression_CNN_n{n_points}_{transformation}_noise{noise_percent}_fold{best_fold}.pkl"
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)
                        with open(save_path, 'wb') as f:
                            pickle.dump(best_model, f)
                                            
                    all_results.append({
                        'n_points': n_points,
                        'transformation': transformation,
                        'noise_percent': noise_percent,
                        'model': name,
                        'mean_mape': np.mean(mape_scores),
                        'std_mape': np.std(mape_scores),
                        'pval': np.mean(pval_scores),
                        'last_fold_preds': preds_list[-1].tolist(),
                        'last_fold_true': y_true_list[-1].tolist()
                    })
                    print(all_results)
        #df = pd.DataFrame(all_results)
        #df.to_csv(f'regression_results_n{n_points}.csv', index=False)


def classification_experiment_run():
    for n_points in n_points_list:
        all_results = []

        for transformation in transformation_list:
            y_data = y_set(balanced)['defect']
            y_test = y_set(test)['defect']

            label_map = {label: i for i, label in enumerate(set(y_data) | set(y_test))}
            y_data = np.array([label_map[label] for label in y_data])
            y_test = np.array([label_map[label] for label in y_test])

            for noise_percent in noise_levels:
                X_data = X_set(balanced, transformation, n_points, noise_percent=noise_percent)[0]
                X_test = X_set(test, transformation, n_points, noise_percent=noise_percent)[0]

                scaler = StandardScaler()
                X_data = scaler.fit_transform(X_data)
                X_test = scaler.transform(X_test)

                X = np.concatenate((X_data, X_test), axis=0)
                y = np.concatenate((y_data, y_test), axis=0)
                X_dl = np.expand_dims(X, axis=-1).astype(np.float32)  # (batch, timesteps, 1)
                X_dl = np.transpose(X_dl, (0, 2, 1))  # (batch, 1, timesteps) – required for PyTorch CNN

                input_shape = X.shape[1]

                model_fns = {                 
                    'CNN': lambda: NeuralNetClassifier(
                        module=TorchCNNClassifier,
                        module__input_shape=(input_shape, 1),
                        module__num_classes=4,
                        max_epochs=150,
                        batch_size=64,
                        optimizer=torch.optim.Adam,
                        criterion=torch.nn.CrossEntropyLoss,
                        verbose=0,
                        device='cuda' if torch.cuda.is_available() else 'cpu'
                    ),
                }

                cv = KFold(n_splits=10, shuffle=True, random_state=1)

                for name, model_fn in model_fns.items():
                    is_dl = name in ['MLP', 'CNN', 'LSTM']
                    tasks = [
                        delayed(run_classification_fold)(model_fn, X, X_dl, y, train_idx, test_idx, is_dl)
                        for train_idx, test_idx in cv.split(X)
                    ]
                    results_fold = Parallel(n_jobs=2, backend='loky')(tasks)
                    acc_scores, f1_scores, preds_list, y_true_list, models = zip(*results_fold)

                    # Save best CNN model for transfer learning
                    if name == 'CNN':
                        best_fold = np.argmax(acc_scores)
                        best_model = models[best_fold]
                        save_path = f"saved_models/classification_CNN_n{n_points}_{transformation}_noise{noise_percent}_fold{best_fold}.pkl"
                        os.makedirs(os.path.dirname(save_path), exist_ok=True)
                        with open(save_path, 'wb') as f:
                            pickle.dump(best_model, f)

                    all_results.append({
                        'n_points': n_points,
                        'transformation': transformation,
                        'noise_percent': noise_percent,
                        'model': name,
                        'mean_acc': np.mean(acc_scores),
                        'std_acc': np.std(acc_scores),
                        'f1_macro': np.mean(f1_scores),
                        'last_fold_preds': preds_list[-1].tolist(),
                        'last_fold_true': y_true_list[-1].tolist()
                    })

        df = pd.DataFrame(all_results)
        df.to_csv(f'classification_results_n{n_points}.csv', index=False)


# Run experiments
regression_experiment_run()

