# app.py
from fastapi import FastAPI, File, UploadFile
from tensorflow import keras
from PIL import Image
import numpy as np
import io
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # allow all origins
    allow_credentials=True,
    allow_methods=["*"],        # allow all HTTP methods
    allow_headers=["*"],        # allow all headers
)

# ---------------------------
# Load model
# ---------------------------
model = keras.models.load_model("potato_disease.h5", compile = False)

class_names = ['Early_Blight', 'Healthy', 'Late_Blight']
# ---------------------------
# Prediction function
# ---------------------------
def predict_image(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    img = img.resize((128, 128))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    score = predictions[0]  # Already raw logits/probabilities
    predicted_class = class_names[np.argmax(score)]
    confidence = float(100 * np.max(score))
    return predicted_class, confidence

# ---------------------------
# FastAPI POST endpoint
# ---------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img_bytes = await file.read()
    predicted_class, confidence = predict_image(img_bytes)

    return {
        "class": predicted_class,
        "confidence": round(confidence, 2)
    }
