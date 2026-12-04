
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

st.title('Transaction Risk Screening')
st.caption('Simulated fraud risk indicators for human review')
b = joblib.load(Path(__file__).parent / 'model.joblib')
upload = st.file_uploader('Upload engineered transaction CSV', type='csv')
if upload is not None:
    df = pd.read_csv(upload)
    if not set(b['features']).issubset(df.columns):
        st.error('Required engineered features are missing.')
    else:
        X = df[b['features']].apply(pd.to_numeric, errors='coerce')
        if X.isnull().any().any() or not np.isfinite(X.to_numpy()).all():
            st.error('Invalid feature values.')
        else:
            model = b['model']
            if b['name'].startswith('Logistic Regression'):
                score = model.predict_proba(b['scaler'].transform(X))[:,1]
            elif b['name'] == 'Isolation Forest':
                score = -model.score_samples(X)
            else:
                score = model.predict_proba(X)[:,1]
            df['Risk Score'] = score
            df['Risk'] = np.where(score>=b['high'],'High',np.where(score>=b['medium'],'Medium','Low'))
            st.metric('High Risk Transactions', int((df['Risk']=='High').sum()))
            st.bar_chart(df['Risk'].value_counts())
            st.dataframe(df.sort_values('Risk Score',ascending=False))
            st.download_button('Download Results',df.to_csv(index=False),'screening.csv')
