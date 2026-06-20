import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd

from src.data_processor   import DataProcessor
from src.nlp_engine       import NLPEngine
from src.ml_classifier    import ExpenseClassifier
from src.predictor        import Predictor
from src.report_generator import ReportGenerator
from src.visualizer       import Visualizer

MODEL_PATH = 'models/classifier.pkl'

@st.cache_resource
def load_or_train_model():
    import os
    from src.data_processor import DataProcessor
    from src.nlp_engine     import NLPEngine
    from src.ml_classifier  import ExpenseClassifier
    import pandas as pd
    nlp = NLPEngine()
    clf = ExpenseClassifier()
    if os.path.exists(MODEL_PATH):
        clf.load(MODEL_PATH)
    else:
        st.info('Training AI model for the first time, please wait...')
        dp = DataProcessor()
        df = dp.load('data/sample_data.csv')
        X  = nlp.preprocess_series(df['description'])
        y  = df['category']
        clf.train(X, y)
        os.makedirs('models', exist_ok=True)
        clf.save(MODEL_PATH)
    return nlp, clf

st.set_page_config(page_title='AI Expense Analyzer', layout='wide')
st.markdown("""
<style>

.stApp{
    background: linear-gradient(
        135deg,
        #0f172a,
        #111827,
        #1e293b
    );
}

h1{
    color:white !important;
}

            [data-testid="stSidebar"]{
    background: linear-gradient(
        180deg,
        #111827,
        #0f172a
    );
    border-right:1px solid #334155;
}

.stButton > button{
    border-radius:12px;
    background:linear-gradient(90deg,#06b6d4,#3b82f6);
    color:white;
    border:none;
}

.stButton > button:hover{
    transform:scale(1.02);
}

div[data-testid="metric-container"]{
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(59,130,246,0.2);
    padding: 15px;
    border-radius: 15px;
    box-shadow: 0 0 15px rgba(59,130,246,0.1);
}
                 
</style>
""", unsafe_allow_html=True)

st.markdown("""
<h1 style="
font-size:70px;
font-weight:900;
margin-bottom:0px;
background: linear-gradient(90deg,#38bdf8,#3b82f6,#8b5cf6);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
">
💸 AI-Powered Expense Analyzer and Recommendation System
</h1>

<p style="
font-size:22px;
color:#cbd5e1;
margin-top:-10px;
margin-bottom:25px;
">
Track • Analyze • Save with AI
</p>
""", unsafe_allow_html=True)


st.markdown("""
<p style='font-size:18px;color:#cbd5e1;'>
Upload your transaction CSV and get instant AI-driven insights.
</p>
""", unsafe_allow_html=True)

st.markdown("""
<div style="
padding:30px;
border-radius:25px;
background:linear-gradient(135deg,#0f172a,#1e293b);
border:1px solid rgba(59,130,246,0.3);
box-shadow:0 0 30px rgba(59,130,246,0.15);
margin-top:15px;
margin-bottom:20px;
">

<h2 style="color:#38bdf8;">
🤖 AI Financial Assistant
</h2>

<p style="font-size:18px;color:#cbd5e1;">
Upload transactions, detect spending habits,
predict savings opportunities and receive AI-powered recommendations instantly.
</p>

</div>
""", unsafe_allow_html=True)


st.sidebar.header('Settings')
uploaded = st.sidebar.file_uploader('Upload Transactions CSV', type=['csv'])
income   = st.sidebar.number_input('Your Monthly Income (Rs)', value=50000, step=1000)
use_ai   = st.sidebar.checkbox('Use AI to auto-classify categories', value=True)

if uploaded is None:

    st.markdown("""
    <div style="
    padding:20px;
    border-radius:15px;
    background:rgba(59,130,246,0.15);
    border:1px solid rgba(59,130,246,0.3);
    text-align:center;
    font-size:18px;
    margin-bottom:20px;
    ">
    📂 Upload your transaction CSV from the sidebar to unlock AI insights
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### 📋 Sample CSV Format")

    st.code("""
date,description,amount
2024-01-05,Swiggy order,320
2024-01-06,Ola cab,150
""")

    st.stop()

dp = DataProcessor()
df = dp.clean(pd.read_csv(uploaded))

if use_ai:
    nlp, clf = load_or_train_model()
    X = nlp.preprocess_series(df['description'])
    df['category'] = clf.predict(X)
    st.sidebar.success('AI classification applied')
elif 'category' not in df.columns:
    st.sidebar.warning('Enable AI classification or upload CSV with a category column.')

pred = Predictor()
vis  = Visualizer()
rep  = ReportGenerator()

savings = pred.savings_analysis(df, income)
tips    = pred.budget_recommendations(df)

st.markdown("""
<div style="
padding:15px;
border-radius:15px;
background:linear-gradient(135deg,#172554,#1e293b);
border:1px solid rgba(59,130,246,0.3);
margin-bottom:15px;
">
🚀 Real-Time AI Analysis of Your Spending Patterns
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric('Total Spent',       f"Rs {savings['total_spent']:,}")
c2.metric('Avg Monthly Spend', f"Rs {savings['avg_monthly']:,}")
c3.metric('Savings Rate',      f"{savings['savings_rate_%']}%")
c4.metric('Top Category',      savings['top_category'])

st.markdown('---')
st.subheader('Spending Trends')
col1, col2 = st.columns(2)
col1.plotly_chart(vis.monthly_bar(pred.monthly_trend(df)),   use_container_width=True)
col2.plotly_chart(vis.category_pie(pred.category_split(df)), use_container_width=True)

col3, col4 = st.columns(2)
col3.plotly_chart(vis.daily_line(df),                        use_container_width=True)
col4.plotly_chart(vis.daywise_bar(pred.daywise_trend(df)),   use_container_width=True)

st.plotly_chart(vis.category_bar(pred.category_split(df)),   use_container_width=True)

st.markdown('---')
col5, col6 = st.columns(2)

with col5:
    st.subheader('📊 Financial Summary')

    st.markdown(f"""
    <div style="
    padding:20px;
    border-radius:15px;
    background:linear-gradient(135deg,#172554,#1e293b);
    border:1px solid rgba(59,130,246,0.3);
    box-shadow:0 0 15px rgba(59,130,246,0.15);
    ">
    <pre style="color:white;font-size:15px;">
{rep.generate_text_summary(savings)}
    </pre>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.subheader('🤖 AI Budget Recommendations')

    for tip in tips:
        st.markdown(f"""
        <div style="
        padding:18px;
        border-radius:15px;
        background:linear-gradient(135deg,#172554,#1e293b);
        border-left:5px solid #38bdf8;
        margin-bottom:12px;
        box-shadow:0 0 15px rgba(59,130,246,0.15);
        ">
        💡 {tip}
        </div>
        """, unsafe_allow_html=True)

st.markdown('---')
st.subheader('Detailed Data')
with st.expander('Top 10 Highest Transactions'):
    st.dataframe(rep.top_transactions(df), use_container_width=True)
with st.expander('Monthly Breakdown by Category'):
    st.dataframe(rep.monthly_summary(df), use_container_width=True)
with st.expander('Full Raw Data'):
    st.dataframe(df, use_container_width=True)
