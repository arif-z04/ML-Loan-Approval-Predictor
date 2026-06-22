import gradio as gr
import pandas as pd
import pickle
import os

MODEL_PATH = f'{os.getcwd()}/model/best_model.pkl'

with open(MODEL_PATH, 'rb') as f:
    best_model = pickle.load(f)

def predict_loan(Gender, Married, Dependents, Education, Self_Employed,
                 ApplicantIncome, CoapplicantIncome, LoanAmount,
                 Loan_Amount_Term, Credit_History, Property_Area):
    # Map dependents to numeric
    dep_map = {'0': 0.0, '1': 1.0, '2': 2.0, '3+': 3.0}
    dependents_num = dep_map[Dependents]

    total_income = ApplicantIncome + CoapplicantIncome
    loan_to_income = LoanAmount / (total_income + 1e-9)

    input_df = pd.DataFrame({
        'Gender': [Gender],
        'Married': [Married],
        'Dependents': [dependents_num],
        'Education': [Education],
        'Self_Employed': [Self_Employed],
        'ApplicantIncome': [ApplicantIncome],
        'CoapplicantIncome': [CoapplicantIncome],
        'LoanAmount': [LoanAmount],
        'Loan_Amount_Term': [Loan_Amount_Term],
        'Credit_History': [float(Credit_History)],
        'Property_Area': [Property_Area],
        'TotalIncome': [total_income],
        'Loan_to_Income': [loan_to_income]
    })

    pred = best_model.predict(input_df)[0]
    prob = best_model.predict_proba(input_df)[0]
    status = 'Approved' if pred == 1 else 'Rejected'
    confidence = max(prob) * 100
    return f'Loan Status: {status} (Confidence: {confidence:.2f}%)'

inputs = [
    gr.Dropdown(['Male', 'Female'], label='Gender'),
    gr.Dropdown(['Yes', 'No'], label='Married'),
    gr.Dropdown(['0', '1', '2', '3+'], label='Dependents'),
    gr.Dropdown(['Graduate', 'Not Graduate'], label='Education'),
    gr.Dropdown(['Yes', 'No'], label='Self Employed'),
    gr.Number(label='Applicant Income', value=5000),
    gr.Number(label='Coapplicant Income', value=0),
    gr.Number(label='Loan Amount', value=100),
    gr.Number(label='Loan Amount Term', value=360),
    gr.Dropdown([1.0, 0.0], label='Credit History'),
    gr.Dropdown(['Urban', 'Rural', 'Semiurban'], label='Property Area')
]

outputs = gr.Textbox(label='Prediction')

demo = gr.Interface(
    fn=predict_loan,
    inputs=inputs,
    outputs=outputs,
    title='Loan Approval Predictor',
    description='Enter applicant details to get an instant loan approval prediction.'
)

demo.launch(share=True)
