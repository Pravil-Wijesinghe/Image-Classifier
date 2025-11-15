import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

@st.cache_resource
def load_my_model():
    """Load the cats vs dogs classifier model."""
    return load_model('ml-classifier/cats_vs_dogs_classifier.h5')

# Load the model
model = load_my_model()

# Set app title
st.title("Cat vs. Dog Classifier")

# File uploader for images
uploaded_file = st.file_uploader("Upload an image (JPG or PNG)", type=['jpg', 'jpeg', 'png'])

# Check if a file has been uploaded
if uploaded_file is not None:
    # Open the image using PIL
    image = Image.open(uploaded_file)
    
    # Display the uploaded image
    st.image(image, caption="Uploaded Image", use_container_width=True)
    
    # Preprocess the image
    # Resize to (150, 150)
    image = image.resize((150, 150))
    
    # Convert to NumPy array
    image_array = np.array(image)
    
    # Rescale (divide by 255.0)
    image_array = image_array / 255.0
    
    # Expand dimensions to be a batch of 1
    image_array = np.expand_dims(image_array, axis=0)
    
    # Make prediction with spinner
    with st.spinner("Predicting..."):
        prediction = model.predict(image_array)
    
    # Get the prediction result (value between 0 and 1)
    result = prediction[0][0]
    
    # Display the prediction
    if result > 0.5:
        st.success("Prediction: DOG 🐶")
    else:
        st.success("Prediction: CAT 🐱")
    
    # Optionally show the confidence score
    confidence = result if result > 0.5 else 1 - result
    st.write(f"Confidence: {confidence:.2%}")

