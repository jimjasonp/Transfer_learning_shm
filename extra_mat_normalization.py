from new_functions import X_set_alternative as X_set
from sklearn.preprocessing import StandardScaler,MinMaxScaler
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

extradataother = r'C:\projects\thesis\all_datasets\ExtraDataOtherMaterial'
dataother = r'C:\projects\thesis\all_datasets\Diff_mat'
random = r'C:\projects\thesis\all_datasets\random_data' # r'C:\projects\thesis\all_datasets\Balanced_Data' or r'C:\projects\thesis\all_datasets\random_data'
balanced = r'C:\projects\thesis\all_datasets\Balanced_Data'

transformation = 'fourier'
noise_percent = 0
n_points = 750
damage = 'dmg' # 'dmg' or 'defect' or 'cnn'

X_random = X_set(random, transformation, n_points, noise_percent=noise_percent)[0]
X_other = X_set(dataother, transformation, n_points, noise_percent=noise_percent)[0]
X_test = X_set(balanced, transformation, n_points, noise_percent=noise_percent)[0]


# === Normalize using joint scaler (across source and target) ===
scaler = MinMaxScaler()
X_all = np.vstack([X_random, X_other])
scaler.fit(X_all)

X_random_scaled = scaler.transform(X_random)
X_other_scaled = scaler.transform(X_other)
X_test_scaled = scaler.transform(X_test)

'''# === Visualization ===
# Optionally visualize mean ± std to get a better overview
mean_random = X_random_scaled.mean(axis=0)
std_random = X_random_scaled.std(axis=0)

mean_other = X_other_scaled.mean(axis=0)
std_other = X_other_scaled.std(axis=0)

x = np.arange(len(mean_random))'''

plt.figure(figsize=(12, 6))
'''plt.plot(x, mean_random, label='Random (mean)', color='blue')
plt.fill_between(x, mean_random - std_random, mean_random + std_random, alpha=0.3, color='blue')

plt.plot(x, mean_other, label='Other Material (mean)', color='orange')
plt.fill_between(x, mean_other - std_other, mean_other + std_other, alpha=0.3, color='orange')'''


plt.plot(X_other_scaled[0][:375])
plt.plot(X_random_scaled[0][:375])

plt.legend()
plt.title("Mean ± Std Comparison After Joint Normalization")
plt.xlabel("Feature Index")
plt.ylabel("Scaled Feature Value")
plt.grid(True)
plt.tight_layout()
plt.show()