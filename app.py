from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pickle
import numpy as np
import json
import os

app = Flask(__name__)
CORS(app)

# Load model and columns
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('columns.json', 'r') as f:
    data_columns = json.load(f)['data_columns']

locations = [col for col in data_columns if col not in ['total_sqft', 'bath', 'balcony', 'bhk']]


def predict_price(location, sqft, bath, bhk, balcony):
    try:
        loc_index = data_columns.index(location.lower())
    except ValueError:
        loc_index = -1

    x = np.zeros(len(data_columns))
    x[data_columns.index('total_sqft')] = sqft
    x[data_columns.index('bath')] = bath
    x[data_columns.index('bhk')] = bhk
    x[data_columns.index('balcony')] = balcony

    if loc_index >= 0:
        x[loc_index] = 1

    return round(float(model.predict([x])[0]), 2)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/get_location_names', methods=['GET'])
def get_location_names():
    return jsonify({'locations': sorted(locations)})


@app.route('/predict_home_price', methods=['POST'])
def predict_home_price():
    data = request.get_json()
    try:
        total_sqft = float(data['total_sqft'])
        location = data['location']
        bhk = int(data['bhk'])
        bath = int(data['bath'])
        balcony = int(data['balcony'])

        # Reject physically impossible combinations
        min_sqft_per_bhk = 150
        if total_sqft < bhk * min_sqft_per_bhk:
            return jsonify({
                'error': f'Total area too small for {bhk} BHK. Minimum recommended: {bhk * min_sqft_per_bhk} sq ft.'
            }), 400

        estimated_price = predict_price(location, total_sqft, bath, bhk, balcony)

        # Safety clamp: price should never be negative
        estimated_price = max(1.0, estimated_price)

        return jsonify({'estimated_price': estimated_price})
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
