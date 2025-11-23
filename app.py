import streamlit as st
import numpy as np
from PIL import Image
from keras.models import load_model

# Load the pre-trained Keras model
@st.cache_resource
def get_model():
    model = load_model('model1_cifar_10epoch.h5')
    return model

model = get_model()

# Define the class labels for CIFAR-10
class_names = {
    0: 'aeroplane',
    1: 'automobile',
    2: 'bird',
    3: 'cat',
    4: 'deer',
    5: 'dog',
    6: 'frog',
    7: 'horse',
    8: 'ship',
    9: 'truck'
}

# Function to preprocess the image
def preprocess_image(image):
    # Resize to 32x32
    image = image.resize((32, 32))
    # Convert to NumPy array
    image = np.array(image)
    # Expand dimensions to create a batch of 1
    image = np.expand_dims(image, axis=0)
    # Normalize the image
    image = image.astype('float32') / 255.0
    return image

# Streamlit app layout
st.title("CIFAR-10 Image Classifier")
st.write("Upload an image and the model will predict its class from CIFAR-10 dataset.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image and wait for user to click classify
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image.', use_column_width=True)
    st.write("")
    st.info("Click the button below to classify the uploaded image.")

    # Button to trigger classification explicitly
    if st.button("Classify image"):
        with st.spinner("Classifying..."):
            # Preprocess the image
            processed_image = preprocess_image(image)

            # Make prediction
            predictions = model.predict(processed_image)
            predicted_class_index = np.argmax(predictions, axis=1)[0]
            predicted_class_name = class_names[predicted_class_index]
            confidence = np.max(predictions) * 100

            st.success(f"Prediction: {predicted_class_name} (Confidence: {confidence:.2f}%)")
