import os
import joblib
import pandas as pd
import requests
import streamlit as st
from mlops_lab.train_custom import ROOT, FEATURES, train
st.title('Lab 6 | Diabetes regression demonstration')
st.warning('Educational demonstration only. Not for clinical decisions. Inputs are scaled dataset features, not raw medical measurements.')
df=pd.read_csv(ROOT/'data/dataset.csv')
page=st.sidebar.radio('Page',['Prediction','Use your own data'])
if page=='Use your own data':
    upload=st.file_uploader('Upload CSV with the same feature columns and target',type='csv')
    if upload: df=pd.read_csv(upload)
    if not set(FEATURES+['target']).issubset(df.columns) or len(df)<100:
        st.error('Need at least 100 rows and all required columns.'); st.stop()
    st.write(df.head()); st.write(df.describe()); st.write('Missing values',df.isna().sum()); st.write('Duplicates',int(df.duplicated().sum()))
    st.bar_chart(pd.cut(df.target,10).value_counts(sort=False).rename_axis('interval').reset_index().assign(interval=lambda x:x.interval.astype(str)).set_index('interval'))
    st.scatter_chart(df,x='bmi',y='target'); st.dataframe(df.corr(numeric_only=True))
    kind=st.selectbox('Model',['Baseline','Linear Regression','Random Forest']); trees=st.selectbox('Number of trees (Random Forest only)',[100,200]);
    if 'history' not in st.session_state: st.session_state.history=[]
    if st.button('Train'):
        model,metrics=train(df,kind=kind,trees=trees); st.session_state.history.append(dict(model=kind,trees=trees,**metrics))
    st.subheader('Experiment history'); st.dataframe(st.session_state.history)
else:
    st.subheader('Predict using saved model'); row=st.selectbox('Example row',range(len(df)))
    values={f:st.number_input(f,value=float(df.loc[row,f]),format='%.6f',key=f'{row}-{f}') for f in FEATURES}
    if any(not df[f].min()<=v<=df[f].max() for f,v in values.items()): st.warning('Input outside training dataset range.')
    if st.button('Predict'):
        url=os.getenv('API_URL')
        try:
            if url:
                r=requests.post(url.rstrip('/')+'/predict/custom/regression',json=values,timeout=15); r.raise_for_status(); prediction=r.json()['prediction']
            else: prediction=float(joblib.load(ROOT/'models/regression.joblib').predict(pd.DataFrame([values],columns=FEATURES))[0])
            st.metric('Predicted progression score',f'{prediction:.2f}')
        except Exception as e: st.error(str(e))
