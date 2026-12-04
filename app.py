import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from pathlib import Path

st.set_page_config(page_title='Transaction Risk Screening', page_icon='🛡️', layout='wide')
sns.set_style('whitegrid')
folder = Path(__file__).resolve().parent
# Support both the notebook export folder and files placed beside app.py.
if not (folder / 'model.joblib').exists():
    folder = folder / '101491_results'

@st.cache_resource
def load_model():
    return joblib.load(folder / 'model.joblib')

st.title('AI-Based Transaction Risk Screening')
st.caption('Simulated mobile money fraud risk indicators for human review')
if not (folder / 'model.joblib').exists():
    st.error('model.joblib is missing. Run the export section of the final notebook and copy the 101491_results folder beside app.py.')
    st.stop()
try:
    bundle = load_model()
except Exception as e:
    st.error(f'Model could not be loaded: {e}. Use the same package versions as the training environment.')
    st.stop()
model = bundle['model']
name = bundle['name']
features = bundle['features']
high = bundle['high']
medium = bundle['medium']

# The scoring procedure is identical to the notebook.
def screen(data):
    missing = [col for col in features if col not in data.columns]
    if missing:
        raise ValueError('Missing features: ' + ', '.join(missing))
    X = data[features].apply(pd.to_numeric, errors='coerce').astype('float32')
    if X.empty or not np.isfinite(X.to_numpy()).all():
        raise ValueError('Provide at least one transaction with valid finite numeric features.')
    if name.startswith('Logistic Regression'):
        scores = model.predict_proba(bundle['scaler'].transform(X))[:, 1]
    elif name == 'Isolation Forest':
        scores = -model.score_samples(X)
    else:
        scores = model.predict_proba(X)[:, 1]
    result = data.copy()
    result['Risk Score'] = scores
    result['Risk'] = np.where(scores >= high, 'High', np.where(scores >= medium, 'Medium', 'Low'))
    return result


def read_report(filename):
    path = folder / filename
    if path.exists():
        return pd.read_csv(path)
    st.info(f'{filename} is not available. Export it from the notebook to display this section.')
    return None


def show_results(result):
    cols = st.columns(4)
    cols[0].metric('Transactions', f'{len(result):,}')
    for col, level in zip(cols[1:], ['Low', 'Medium', 'High']):
        col.metric(level + ' risk', f'{(result.Risk == level).sum():,}')
    counts = result['Risk'].value_counts().reindex(['Low', 'Medium', 'High'], fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    bars = ax.bar(counts.index, counts.values, color=['#289B77', '#E4AD37', '#CE5056'])
    ax.bar_label(bars, padding=3)
    ax.set(title='Transaction Risk Distribution', xlabel='Review Priority', ylabel='Transactions')
    ax.margins(y=.2)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    level = st.selectbox('Filter screening results', ['All', 'High', 'Medium', 'Low'])
    view = result if level == 'All' else result[result.Risk == level]
    st.dataframe(view.sort_values('Risk Score', ascending=False), use_container_width=True)
    st.download_button('Download all screening results', result.to_csv(index=False), 'screening_results.csv', 'text/csv')

st.sidebar.header('Navigation')
page = st.sidebar.radio('Select a page', ['Overview', 'Batch Screening', 'Individual Screening', 'Model Comparison', 'Explainability'])
st.sidebar.info(f'Selected model: {name}')
st.sidebar.caption('Risk scores are not calibrated probabilities. Alerts are not proof of scam victimisation.')

if page == 'Overview':
    st.header('Model Overview')
    st.write('Selected using validation F1, with average precision as a tie-breaker. Independent test results are displayed below.')
    a, b, c = st.columns(3)
    a.metric('Selected model', name)
    b.metric('Medium risk threshold', f'{medium:.4f}')
    c.metric('High risk threshold', f'{high:.4f}')
    report = read_report('model_comparison.csv')
    if report is not None:
        row = report[report.Model == name]
        if not row.empty:
            cols = st.columns(4)
            for col, metric in zip(cols, ['Precision', 'Recall', 'F1', 'AP']):
                col.metric(metric, f'{row.iloc[0][metric]:.4f}')
    summary = read_report('risk_summary.csv')
    if summary is not None:
        st.subheader('Risk Classification on Held-out Test Data')
        st.dataframe(summary, use_container_width=True)
    st.info('The system screens simulated transactions, not verified scam victims. High-risk alerts require human review.')

elif page == 'Batch Screening':
    st.header('Batch Transaction Screening')
    st.write('Upload an engineered CSV using the same columns as the notebook. Raw PaySim CSV files do not contain the required historical features.')
    with st.expander('Required feature columns'):
        st.write(features)
    example = folder / 'example_transactions.csv'
    if example.exists():
        st.download_button('Download example CSV', example.read_bytes(), example.name, 'text/csv')
    source = st.radio('Data source', ['Example transactions', 'Upload CSV'])
    data = None
    try:
        if source == 'Example transactions':
            if example.exists():
                data = pd.read_csv(example)
            else:
                st.warning('Example CSV is missing.')
        else:
            upload = st.file_uploader('Upload engineered transactions', type='csv')
            if upload is not None:
                data = pd.read_csv(upload)
        if data is not None:
            st.caption(f'{len(data):,} rows loaded')
            show_results(screen(data))
    except Exception as e:
        st.error(str(e))

elif page == 'Individual Screening':
    st.header('Individual Transaction Screening')
    st.write('Enter account history totals calculated from strictly earlier hourly steps. Do not include the current transaction or other transactions in its hour. This page does not retrieve or reconstruct account histories.')
    types = [col[5:] for col in features if col.startswith('type_')]
    with st.form('transaction'):
        left, right = st.columns(2)
        with left:
            amount = st.number_input('Transaction amount', min_value=0.0, value=1000.0)
            step = st.number_input('Simulation step (hour)', min_value=1, value=1, step=1)
            kind = st.selectbox('Transaction type', types)
            sender_count = st.number_input('Previous sender transactions', min_value=0, value=0, step=1)
            sender_mean = st.number_input('Previous sender average amount', min_value=0.0, value=0.0)
        with right:
            recipient_count = st.number_input('Previous recipient transactions', min_value=0, value=0, step=1)
            recipient_total = st.number_input('Previous recipient total amount', min_value=0.0, value=0.0)
        submit = st.form_submit_button('Assess transaction risk')
    if submit:
        if (sender_count == 0 and sender_mean != 0) or (recipient_count == 0 and recipient_total != 0):
            st.error('Accounts with zero previous transactions must have zero historical amounts.')
        else:
            log_amount = np.log1p(amount)
            row = {'log_amount': log_amount, 'hour': (step-1)%24,
                   'sender_count': sender_count, 'sender_mean': sender_mean,
                   'sender_has_history': int(sender_count > 0),
                   'sender_deviation': abs(log_amount-np.log1p(sender_mean)) if sender_count else 0,
                   'recipient_count': recipient_count, 'recipient_total': recipient_total,
                   'recipient_mean': recipient_total/recipient_count if recipient_count else 0,
                   'recipient_has_history': int(recipient_count > 0)}
            for t in types:
                row['type_'+t] = int(t == kind)
            try:
                result = screen(pd.DataFrame([row]))
                score = result.iloc[0]['Risk Score']
                level = result.iloc[0]['Risk']
                a, b = st.columns(2)
                a.metric('Risk score', f'{score:.6f}')
                b.metric('Review priority', level)
                if level == 'High':
                    st.warning('Prioritise for human review. This is not a confirmed fraud finding.')
                elif level == 'Medium':
                    st.info('Consider additional verification.')
                else:
                    st.success('Lower review priority. Fraud cannot be ruled out.')
                st.dataframe(result, use_container_width=True)
            except Exception as e:
                st.error(str(e))

elif page == 'Model Comparison':
    st.header('Independent Test Performance')
    report = read_report('model_comparison.csv')
    if report is not None:
        st.dataframe(report.round(4), use_container_width=True)
        fig, ax = plt.subplots(figsize=(12, 5))
        report.set_index('Model')[['Precision','Recall','F1','AP']].plot.bar(ax=ax, color=sns.color_palette('Set2',4))
        ax.set(title='Detection Method Comparison', xlabel='Detection Method', ylabel='Score', ylim=(0,1.05))
        ax.legend(title='Metric')
        plt.xticks(rotation=30, ha='right')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        selected = st.selectbox('Confusion matrix model', report.Model.tolist())
        r = report[report.Model == selected].iloc[0]
        fig, ax = plt.subplots(figsize=(5,3.5))
        sns.heatmap(np.array([[r.TN,r.FP],[r.FN,r.TP]], dtype=int), annot=True, fmt=',d', cmap='YlGnBu', xticklabels=['Legitimate','Fraud'], yticklabels=['Legitimate','Fraud'], ax=ax)
        ax.set(title=selected, xlabel='Predicted Class', ylabel='Actual Class')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    st.subheader('Behavioural Feature Contribution')
    comparison = read_report('behaviour_comparison.csv')
    if comparison is not None:
        st.dataframe(comparison.round(4), use_container_width=True)
    st.subheader('Validation Results')
    validation = read_report('validation.csv')
    if validation is not None:
        st.dataframe(validation.round(4), use_container_width=True)

else:
    st.header('Explainable AI')
    importance = read_report('feature_importance.csv')
    if importance is not None:
        importance = importance.sort_values('Mean Absolute SHAP', ascending=True)
        fig, ax = plt.subplots(figsize=(10,6))
        ax.barh(importance['Feature'], importance['Mean Absolute SHAP'], color=sns.color_palette('mako',len(importance)))
        ax.set(title='SHAP Feature Importance', xlabel='Mean Absolute SHAP Value', ylabel='Model Feature')
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(importance.sort_values('Mean Absolute SHAP', ascending=False), use_container_width=True)
    st.caption('Global feature importance is taken from the notebook SHAP sample. It is not an explanation of a newly uploaded transaction or evidence of causation.')
