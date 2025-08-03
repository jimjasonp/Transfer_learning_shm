from adapt.feature_based import TCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_percentage_error

import numpy as np
import matplotlib.pyplot as plt
import os,sys

# Add project path
thesis_path = os.path.abspath(r"C:\projects\thesis")
if thesis_path not in sys.path:
    sys.path.append(thesis_path)

from helper_functions import y_set
from new_functions import X_set_alternative as X_set

# === Load datasets ===
extradataother = r'C:\projects\thesis\all_datasets\ExtraDataOtherMaterial'
dataother = r'C:\projects\thesis\all_datasets\Diff_mat'
random = r'C:\projects\thesis\all_datasets\random_data'
balanced = r'C:\projects\thesis\all_datasets\Balanced_Data'

transformation = 'fourier'
noise_percent = 0
n_points = 750

# === Extract input data ===
X_source = X_set(random, transformation, n_points, noise_percent=noise_percent)[0]
X_target_train = X_set(dataother, transformation, n_points, noise_percent=noise_percent)[0]
X_target_test = X_set(balanced, transformation, n_points, noise_percent=noise_percent)[0]

# === Normalize both domains together ===
scaler = MinMaxScaler()
X_all = np.vstack([X_source, X_target_train, X_target_test])
scaler.fit(X_all)
X_source = scaler.transform(X_source)
X_target_train = scaler.transform(X_target_train)
X_target_test = scaler.transform(X_target_test)

# === Load and reshape target values ===
y_source = np.array(y_set(random)['dmg']).reshape(-1, 1)
y_target_train = np.array(y_set(dataother)['dmg']).reshape(-1, 1)
y_target_test = np.array(y_set(balanced)['dmg']).reshape(-1, 1)




# === TCA for domain adaptation ===
tca = TCA(
    Xt=X_target_train,
    kernel="linear",  # try "rbf" if needed
    n_components=20
)

X_source_tca = tca.fit_transform(X_source, y_source)
X_target_test_tca = tca.transform(X_target_test)

# === Fit regression model on transformed source data ===
model = Ridge(alpha=1.0)
model.fit(X_source_tca, y_source)

# === Evaluate ===
y_pred = model.predict(X_target_test_tca)
mape = mean_absolute_percentage_error(y_target_test, y_pred)
print(f"TCA Transfer Learning MAPE on Target Test: {mape:.4f}")

# === Optional Visualization ===
plt.figure(figsize=(12, 5))
plt.plot(X_source[0][:375], label='Original Source Sample')
plt.plot(X_target_train[0][:375], label='Original Target Sample')
plt.title("Source vs Target Sample (Pre-TCA)")
plt.legend()