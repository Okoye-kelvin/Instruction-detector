import streamlit as st
import pandas as pd
import numpy as np
import joblib
from keras.models import load_model
import matplotlib.pyplot as plt

st.set_page_config(page_title="Intrusion Detection System", page_icon="🛡️", layout="wide")

# Load model and scaler
@st.cache_resource
def load_resources():
    model = load_model("model_ann.h5")
    scale = joblib.load("scale.pkl")
    return model, scale

model, scale = load_resources()

# Required features used during training
required_features = [
    'Destination Port', 'Bwd Packet Length Min', 'Bwd Packet Length Mean', 'Bwd Packets/s',
    'PSH Flag Count', 'URG Flag Count', 'Avg Fwd Segment Size', 'Avg Bwd Segment Size', 'Min Packet Length'
]

# Streamlit page setup
st.title("🛡️ AI-Powered Intrusion Detection System")
st.markdown("Upload a **.csv file** containing relevant network flow data to detect possible intrusions.")

# File uploader
uploaded_file = st.file_uploader("📄 Upload a CSV file", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    # 🧼 Clean column names: remove leading/trailing spaces
    df.columns = df.columns.str.strip()

    st.subheader("📌 Cleaned Headers in Uploaded CSV")
    st.code(df.columns.tolist(), language='python')

    # 🔍 Check for required features
    missing = [col for col in required_features if col not in df.columns]
    if missing:
        st.error(f"❌ Missing required columns: {missing}")
        st.stop()
    else:
        st.success("✅ All required features are present in the uploaded file.")

        # Filter only required features
        df_input = df[required_features]

        # Scale data
        df_scaled = scale.transform(df_input)

        # Predict
        predictions = model.predict(df_scaled)
        predicted_labels = ['Intrusion' if p > 0.5 else 'Benign' for p in predictions]

        # Attach predictions to DataFrame
        df_results = df.copy()
        df_results['Prediction'] = predicted_labels

        # Display result
        st.subheader("📊 Prediction Results")
        st.dataframe(df_results.style.applymap(
            lambda x: 'background-color: #ffcccc' if x == 'Intrusion' else 'background-color: #ccffcc',
            subset=['Prediction']
        ))

        # Pie chart summary
        st.subheader("📈 Attack Type Summary")
        summary = pd.Series(predicted_labels).value_counts()
        fig, ax = plt.subplots()
        ax.pie(summary, labels=summary.index, autopct='%1.1f%%', startangle=50, colors=['red', 'green'])
        ax.axis('equal')
        st.pyplot(fig)
