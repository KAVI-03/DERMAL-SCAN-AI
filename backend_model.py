# backend_model.py
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image
import tensorflow as tf

# ---------------- CONFIG ----------------
MODEL_PATH = 'final_efficientnet_model_2'  # Your trained h5 model
CLASSES = ['wrinkles', 'dark spots', 'puffy eyes', 'clear skin']
IMG_SIZE = 224

# ---------------- LOAD MODEL ----------------
def load_trained_model():
    """
    Loads the h5 model in a safe way for inference.
    """
    # Force TF to use Keras custom object scope to avoid internal preprocessing issues
    custom_objects = {
        'Functional': tf.keras.models.Model  # Fix for Functional model serialization
    }
    model = load_model(MODEL_PATH, compile=False, custom_objects=custom_objects)
    return model

model = load_trained_model()

# ---------------- PREDICTION FUNCTION ----------------
def predict_image(image: Image.Image):
    """
    Takes a PIL image, preprocesses it, and returns class probabilities.
    """
    img = image.convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    
    # Preprocess here instead of inside the model
    img_array = preprocess_input(img_array)

    preds = model.predict(img_array)[0]
    # Map predictions to class names
    pred_dict = {CLASSES[i]: float(preds[i]) for i in range(len(CLASSES))}
    return pred_dict
