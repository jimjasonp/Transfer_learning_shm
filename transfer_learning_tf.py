# transfer_learning_tf.py
import sys
import os
import pickle
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler
from new_functions import parity_plot

# Add project path
thesis_path = os.path.abspath(r"C:\projects\thesis")
if thesis_path not in sys.path:
    sys.path.append(thesis_path)

from helper_functions import y_set, X_set

# Paths
train_path = r'C:\projects\thesis\all_datasets\Diff_mat'
test_path = r'C:\projects\thesis\all_datasets\ExtraDataOtherMaterial'

X_train = X_set(train_path, 'fourier', 750, 0)[0]
X_test = X_set(test_path, 'fourier', 750, 0)[0]
y_train = y_set(train_path)['dmg']
y_test = y_set(test_path)['dmg']

# === Load saved scaler from training script ===
with open("saved_models/regression_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

X_train = scaler.transform(X_train)
X_test = scaler.transform(X_test)

# Ensure 3D shape for Conv1D
X_train = np.expand_dims(X_train, axis=-1)  # (batch, timesteps, 1)
X_test = np.expand_dims(X_test, axis=-1)

# === Load base model ===
base_model = tf.keras.models.load_model("saved_models/regression_CNN_best_model.h5")

# === Transfer Learning Setup ===
for layer in base_model.layers[:-3]:
    layer.trainable = False
for layer in base_model.layers[-3:]:
    layer.trainable = True

# Create new model
transfer_model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1)
])

# === Compile and Train ===
transfer_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss='mae',
    metrics=['mape']
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)
]

transfer_model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.1)#, callbacks=callbacks)

# === Evaluate and Visualize ===
loss, mape = transfer_model.evaluate(X_test, y_test)
y_pred = transfer_model.predict(X_test)
parity_plot(y_test, y_pred, mape)
