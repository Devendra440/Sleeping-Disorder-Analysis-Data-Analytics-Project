from flask import Flask, render_template, request
import joblib
import numpy as np
import os

# Initialize the Flask application
app = Flask(__name__)

# ✅ FIX: Load the pre-trained model using an absolute path
basedir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(basedir, 'models', 'sleep_disorder_model.pkl')
model = joblib.load(model_path)

# Route to display the form for prediction
@app.route('/')
def index():
    return render_template('index.html')

# Route to handle form submission and prediction
@app.route('/predict', methods=['POST'])
def predict():
    age = int(request.form['age'])
    gender = int(request.form['gender'])
    sleep_duration = float(request.form['sleep_duration'])
    physical_activity = float(request.form['physical_activity'])
    stress_level = float(request.form['stress_level'])
    bmi_category = int(request.form['bmi_category'])
    systolic_bp = int(request.form['systolic_bp'])
    diastolic_bp = int(request.form['diastolic_bp'])
    heart_rate = int(request.form['heart_rate'])
    daily_steps = int(request.form['daily_steps'])
    smoking = int(request.form['smoking'])
    alcohol_consumption = int(request.form['alcohol_consumption'])

    input_features = np.array([[age, gender, sleep_duration, physical_activity, stress_level,
                                bmi_category, systolic_bp, diastolic_bp, heart_rate, daily_steps,
                                smoking, alcohol_consumption]])

    prediction = model.predict(input_features)

    if prediction == 0:
        result = "No Sleep Disorder"
        steps = "You're in good health! Keep maintaining a balanced lifestyle."
    elif prediction == 1:
        result = "Mild Sleep Disorder"
        steps = "You should aim to improve your sleep hygiene, reduce stress, and engage in regular physical activity."
    else:
        result = "Severe Sleep Disorder"
        steps = "It's highly recommended to consult a healthcare professional for a personalized plan to manage your sleep disorder."

    return render_template('result.html', prediction=result, steps=steps)

if __name__ == '__main__':
    app.run(debug=True)
