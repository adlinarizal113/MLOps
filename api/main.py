import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, FiniteFloat
from mlops_lab.train_custom import ROOT, FEATURES
app=FastAPI(title='Lab 6 Regression API')
class Input(BaseModel):
    model_config=ConfigDict(extra='forbid')
    age:FiniteFloat; sex:FiniteFloat; bmi:FiniteFloat; bp:FiniteFloat
    s1:FiniteFloat; s2:FiniteFloat; s3:FiniteFloat; s4:FiniteFloat; s5:FiniteFloat; s6:FiniteFloat
@app.get('/health')
def health():
    joblib.load(ROOT/'models/regression.joblib')
    return {'status':'ok'}
@app.post('/predict/custom/regression')
def predict(data:Input):
    model=joblib.load(ROOT/'models/regression.joblib')
    return {'prediction':float(model.predict(pd.DataFrame([data.model_dump()],columns=FEATURES))[0])}
