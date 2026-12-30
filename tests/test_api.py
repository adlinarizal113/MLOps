from fastapi.testclient import TestClient
from api.main import app
from mlops_lab.train_custom import FEATURES
client=TestClient(app)
def test_valid():
    r=client.post('/predict/custom/regression',json=dict.fromkeys(FEATURES,0.0)); assert r.status_code==200; assert isinstance(r.json()['prediction'],float)
def test_invalid():
    values=dict.fromkeys(FEATURES,0.0); values['bmi']='invalid'; assert client.post('/predict/custom/regression',json=values).status_code==422
