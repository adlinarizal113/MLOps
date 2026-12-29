import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
ROOT = Path(__file__).resolve().parents[1]
FEATURES = ['age','sex','bmi','bp','s1','s2','s3','s4','s5','s6']
def train(df, target='target', kind='Linear Regression', trees=100):
    X = df[FEATURES]; y = df[target]
    a,b,c,d = train_test_split(X,y,test_size=.2,random_state=42)
    estimator = {'Baseline': DummyRegressor(), 'Linear Regression': LinearRegression(), 'Random Forest': RandomForestRegressor(n_estimators=trees,random_state=42)}[kind]
    model = make_pipeline(SimpleImputer(strategy='median'),estimator).fit(a,c)
    p=model.predict(b)
    return model, {'MAE':float(mean_absolute_error(d,p)), 'RMSE':float(mean_squared_error(d,p)**.5),'R2':float(r2_score(d,p))}
def main():
    import mlflow
    p=argparse.ArgumentParser(); p.add_argument('task',choices=['regression']); p.add_argument('file'); p.add_argument('--target',default='target'); args=p.parse_args()
    mlflow.set_tracking_uri('sqlite:///'+str(ROOT/'mlflow.db')); mlflow.set_experiment('Lab6 regression')
    df=pd.read_csv(args.file); results=[]
    for kind,trees in [('Baseline',100),('Linear Regression',100),('Random Forest',100),('Random Forest',200)]:
        model,metrics=train(df,args.target,kind,trees)
        with mlflow.start_run(run_name=f'{kind} {trees}'):
            mlflow.log_params({'model':kind,'trees':trees,'test_size':.2,'seed':42}); mlflow.log_metrics(metrics)
        results.append((metrics['RMSE'],model,kind,trees,metrics))
    best=min(results,key=lambda r:r[0]); joblib.dump(best[1],ROOT/'models/regression.joblib')
    pd.DataFrame([dict(model=r[2],trees=r[3],**r[4]) for r in results]).to_csv(ROOT/'models/results.csv',index=False)
    print('Selected:',best[2],best[3],best[4])
if __name__=='__main__': main()
