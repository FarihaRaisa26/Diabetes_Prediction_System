import gradio as gr
import pandas as pd
import pickle
import numpy as np

# 1. Load the Trained Pipeline Model
with open("Lf_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# 2. The Prediction Logic Function
def predict_diabetes(pregnancies, glucose, blood_pressure, skin_thickness,
                     insulin, bmi, diabetes_pedigree, age):
    
    # Pack inputs into a DataFrame
    # Column names MUST match training dataset exactly
    input_df = pd.DataFrame([[
        pregnancies, glucose, blood_pressure, skin_thickness,
        insulin, bmi, diabetes_pedigree, age
    ]],
    columns=[
        'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
        'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'
    ])
    
    
    # Predict
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]
    
    # Return result
    if prediction == 1:
        return f"Diabetic\nRisk Probability: {probability:.2%}"
    else:
        return f"Non-Diabetic\nRisk Probability: {probability:.2%}"


# 3. The App Interface

inputs = [
    gr.Slider(0, 20, step=1, label="Pregnancies"),
    gr.Slider(0, 200, label="Glucose Level"),
    gr.Slider(0, 140, label="Blood Pressure"),
    gr.Slider(0, 100, label="Skin Thickness"),
    gr.Slider(0, 900, label="Insulin"),
    gr.Slider(0, 70, step=0.1, label="BMI"),
    gr.Slider(0.0, 2.5, step=0.01, label="Diabetes Pedigree Function"),
    gr.Slider(0, 120, step=1, label="Age")
]
print(model.feature_names_in_)

app = gr.Interface(
    fn=predict_diabetes,
    inputs=inputs,
    outputs="text",
    title="Diabetes Prediction System",
    description="Enter patient medical details to predict diabetes risk."
)

app.launch(share=True)
