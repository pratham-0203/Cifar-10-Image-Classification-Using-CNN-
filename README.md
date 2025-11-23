# CIFAR-10 Image Classification Project

A deep learning project for classifying images from the CIFAR-10 dataset using a Convolutional Neural Network (CNN).

## Overview

This project implements an image classifier that can identify 10 different object categories from the CIFAR-10 dataset:
- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

## Project Structure

```
cifr/
├── app.py                                    # Streamlit web application
├── image_classification_on_CIFAR_10.ipynb    # Jupyter notebook for model training
├── model1_cifar_10epoch.h5                   # Trained model weights
└── README.md                                 # Project documentation
```

## Features

- **Model Training**: Train a CNN model on the CIFAR-10 dataset
- **Web Interface**: Interactive Streamlit app for image classification
- **Real-time Prediction**: Upload images and get instant predictions

## Requirements

Install the required packages:

```bash
pip install streamlit tensorflow keras numpy pillow matplotlib
```

## Usage

### Running the Streamlit App

1. Make sure the model file (`model1_cifar_10epoch.h5`) is in the project directory
2. Run the Streamlit app:

```bash
streamlit run app.py
```

3. Open your browser and navigate to the URL shown (typically `http://localhost:8501`)
4. Upload an image and click "Classify image" to get predictions

### Training the Model

Open the Jupyter notebook `image_classification_on_CIFAR_10.ipynb` to:
- Load and visualize the CIFAR-10 dataset
- Train the CNN model
- Evaluate model performance
- Save the trained model

## Model Architecture

The model architecture details can be found in the Jupyter notebook. It uses:
- Convolutional layers for feature extraction
- Dropout layers for regularization
- Dense layers for classification

## Technologies Used

- **Python**: Programming language
- **Keras/TensorFlow**: Deep learning framework
- **Streamlit**: Web application framework
- **NumPy**: Numerical computing
- **PIL (Pillow)**: Image processing
- **Matplotlib**: Data visualization

## License

This project is open source and available for educational purposes.

## Author

[Your Name]

## Acknowledgments

- CIFAR-10 dataset by Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton

