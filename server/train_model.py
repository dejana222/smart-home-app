import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import pickle

df = pd.read_csv(
    'household_power_consumption.txt',
    sep=';',
    parse_dates={'dt': ['Date','Time']},
    infer_datetime_format=True,
    na_values=['?'],
    low_memory=False
)

df['Global_active_power'] = pd.to_numeric(df['Global_active_power'], errors='coerce')
df = df.dropna(subset=['Global_active_power'])


df = df.set_index('dt').resample('H').mean().reset_index()
data = df['Global_active_power'].values.reshape(-1,1)

scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

SEQ_LEN = 24
X, y = [], []
for i in range(SEQ_LEN, len(data_scaled)):
    X.append(data_scaled[i-SEQ_LEN:i, 0])
    y.append(data_scaled[i, 0])

X = np.array(X)
y = np.array(y)
X = X.reshape(X.shape[0], X.shape[1], 1)


model = Sequential()
model.add(LSTM(64, input_shape=(SEQ_LEN,1), return_sequences=False))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')

model.fit(X, y, epochs=10, batch_size=64, validation_split=0.1)

model.save('model.h5')
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("✅ Model i scaler su sačuvani: model.h5, scaler.pkl")