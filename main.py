import streamlit as st
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
import plotly.graph_objects as go

st.set_page_config(page_title="Cancer Detection AI", page_icon="🔬", layout="wide")

# Load the trained model
model = tf.keras.models.load_model('Model.h5')

# Define cancer type labels
labels = ['Colon Adenocarcinoma', 'Colon Benign Tissue', 'Lung Adenocarcinoma', 'Lung Benign Tissue', 'Lung Squamous Cell Carcinoma']
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7'] 

def preprocess_image(uploaded_file):
    img = image.load_img(uploaded_file, target_size=(224, 224))  # Adjust size as per model input
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0  # Normalize
    return img_array

def predict_cancer(img_array):
    predictions = model.predict(img_array)[0]  # Get first row if batch size is 1
    return {labels[i]: float(predictions[i]) for i in range(len(labels))}

def plot_predictions(predictions):
    sorted_preds = dict(sorted(predictions.items(), key=lambda x: x[1], reverse=True))
    fig = go.Figure(data=[go.Bar(x=list(sorted_preds.values()), y=list(sorted_preds.keys()), orientation='h',
                                  marker=dict(color=colors), text=[f'{v*100:.1f}%' for v in sorted_preds.values()],
                                  textposition='auto')])
    fig.update_layout(height=400, margin=dict(l=20, r=20, t=20, b=20), xaxis_title="Probability",
                      yaxis_title="", showlegend=False, plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig, use_container_width=True)

# Streamlit UI
st.markdown("<h1 style='text-align: center; color: #2C3E50;'>🔬 Cancer Detection AI</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #7F8C8D;'>Upload a histopathology image for AI-powered cancer classification</p>", unsafe_allow_html=True)
st.markdown("---")

col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader("", type=["jpg", "png", "jpeg"], label_visibility="collapsed")
    if uploaded_file is not None:
        st.image(uploaded_file, use_column_width=True, caption='Uploaded Histopathology Image')

with col2:
    if uploaded_file is not None:
        st.markdown("### 📊 Analysis Results")
        with st.spinner('Analyzing image...'):
            img_array = preprocess_image(uploaded_file)
            predictions = predict_cancer(img_array)
        
        top_pred = max(predictions.items(), key=lambda x: x[1])
        st.success(f"**Top Prediction:** {top_pred[0]} ({top_pred[1]*100:.1f}%)")
        
        with st.expander("📈 View Detailed Probabilities", expanded=True):
            plot_predictions(predictions)