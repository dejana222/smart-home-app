from flask import Flask, jsonify, request
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import pickle
app = Flask(__name__)

MODEL_PATH = 'model.h5'
SCALER_PATH = 'scaler.pkl'
model = load_model(MODEL_PATH, compile=False)
with open(SCALER_PATH, 'rb') as f:
    scaler = pickle.load(f)

SEQUENCE_LENGTH = 24 
@app.route('/predict', methods=['POST'])
def predict():

    data = request.get_json()
    history = data.get('history')
    horizon = int(data.get('horizon', 24))
    if history is None or len(history) < SEQUENCE_LENGTH:
        return jsonify({'error': f'Provide at least {SEQUENCE_LENGTH} historical hourly values under key "history".'}), 400

    hist = np.array(history[-SEQUENCE_LENGTH:]).reshape(-1, 1)
    hist_scaled = scaler.transform(hist)
    
    input_seq = hist_scaled.reshape(1, SEQUENCE_LENGTH, 1)
    preds = []
    current_input = input_seq.copy()
    for _ in range(horizon):
        p = model.predict(current_input)

        preds.append(p.flatten()[0])
       
        current_input = np.concatenate([current_input[:,1:,:], p.reshape(1,1,1)], axis=1)


    preds = np.array(preds).reshape(-1,1)
    preds_inv = scaler.inverse_transform(preds).flatten().tolist()
    return jsonify({'predictions_kwh': preds_inv})
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
