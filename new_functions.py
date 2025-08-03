def X_set_alternative(path, transformation, n_points, noise_percent=None):
    '''
    transformations: 'none', 'fourier'
    - For 'none': returns truncated raw time-series (first n_points), normalized.
    - For 'fourier': returns log-normalized FFT amplitude (max = 1) and frequency vectors (first n_points).
    - Noise (if noise_percent is provided) is added before transformation.
    '''
    import os
    import glob
    import numpy as np
    import pandas as pd
    import sys
    import os

    # Add the absolute path to the thesis project folder
    thesis_path = os.path.abspath(r"C:\projects\thesis")
    if thesis_path not in sys.path:
        sys.path.append(thesis_path)
    from helper_functions import fourier, add_noiz

    sensor_data_list = []
    name_list = []

    for filename in sorted(glob.glob(os.path.join(path, "data*"))):
        filename = filename.removesuffix('.csv')
        name_list.append(filename)

    sensor_data = pd.DataFrame({'name': name_list})
    sensor_data['sensor_index_number'] = [int(i.split('_')[-1]) for i in sensor_data['name']]
    sensor_data = sensor_data.sort_values(by='sensor_index_number')
    new_names = [name + '.csv' for name in sensor_data['name']]

    for filename in new_names:
        df = pd.read_csv(filename, sep=' |,', engine='python').dropna()
        sensor_data_list.append(df)

    freq_list = []
    power_spectrum_list = []
    sensor_names = ['s2', 's3', 's4']

    for sensor in sensor_names:
        for i in range(len(sensor_data_list)):
            sample_sensor = sensor_data_list[i][sensor].values[:n_points]

            if noise_percent is not None:
                sample_sensor = add_noiz(sample_sensor.reshape(1, -1), noise_percent).flatten()

            if transformation == 'fourier':

                # Perform FFT
                fft_values = np.fft.rfft(sample_sensor)
                fft_amplitudes = np.abs(fft_values)

                # Truncate and process
                #fft_amplitudes = fft_amplitudes[:750]
                log_amp = np.log10(fft_amplitudes + 1e-10)
                log_amp -= np.min(log_amp)
                log_amp /= np.max(log_amp)

                power_spectrum = log_amp

                if sensor == 's2':
                    freq = np.fft.fftfreq(sample_sensor.size)
                    freq = freq[:n_points]
                    freq_list.append(freq)

            elif transformation == 'none':
                #sample_sensor = sample_sensor / np.max(np.abs(sample_sensor))  # Normalize raw signal
                power_spectrum = sample_sensor

            power_spectrum_list.append(power_spectrum)

    num_samples = len(power_spectrum_list) // 3
    sensor2_vector = power_spectrum_list[0:num_samples]
    sensor3_vector = power_spectrum_list[num_samples:2 * num_samples]
    sensor4_vector = power_spectrum_list[2 * num_samples:3 * num_samples]

    X = np.concatenate((sensor2_vector, sensor3_vector, sensor4_vector), axis=1)

    return X, sensor2_vector, sensor3_vector, sensor4_vector, freq_list



def parity_plot(y_true,y_pred,mape):
    
    
    '''
    prepei to model na einai ws function
    

    '''

    import matplotlib.pyplot as plt

    plt.scatter(y_true,y_pred,color='r')
    xpoints = ypoints = plt.xlim()
    plt.plot(xpoints, ypoints)
    plt.xlabel('Test Values')
    plt.title(mape)
    plt.ylabel('Predicted Values')
    plt.legend(["y_values", "y=x"], loc="lower right")
    plt.show()


def confusion_matrix_display(y_true,y_pred,accuracy):
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix,ConfusionMatrixDisplay
    cm = confusion_matrix(y_true,y_pred)
    disp = ConfusionMatrixDisplay(cm)
    disp.plot()
    plt.title(accuracy)
    plt.show()


import torch
import torch.nn as nn
import torch.nn.functional as F



class TorchCNNRegressor(nn.Module):
    def __init__(self, input_shape):
        super().__init__()
        if isinstance(input_shape, tuple):
            input_len = input_shape[0]
        else:
            input_len = input_shape
        
        self.conv1 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.2)

        conv_output_size = input_len // 8  # 3 poolings halve each time
        self.fc = nn.Linear(64 * conv_output_size, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


class TorchCNNClassifier(nn.Module):
    def __init__(self, input_shape, num_classes=4):
        super(TorchCNNClassifier, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=input_shape[1], out_channels=16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(0.2)

        # Compute flattened size
        self._to_linear = None
        self._get_flattened_size(input_shape)

        self.fc = nn.Linear(self._to_linear, num_classes)

    def _get_flattened_size(self, input_shape):
        x = torch.zeros(1, input_shape[1], input_shape[0])  # (batch, channels, seq_len)
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        self._to_linear = x.view(1, -1).shape[1]

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x  # Apply CrossEntropyLoss, which expects raw logits
