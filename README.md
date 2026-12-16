# Potato Disease Detection

A machine learning project for classifying potato leaf images into disease categories:

- Early Blight
- Late Blight
- Healthy

This repository includes:

- a training/experimentation notebook
- a FastAPI inference backend
- a simple browser-based frontend
- image dataset folders used for training

---

## Project Structure

```text
potato_disease/
├── potato_disease.ipynb          # Notebook for model training/experiments
├── potato_disease.pkl            # Serialized model/artifact (if used by notebook)
├── web_frame.py                  # Basic Streamlit prototype script
├── datasets/                     # Leaf image dataset (class-wise folders)
└── frontend/
    ├── app.py                    # FastAPI backend for /predict
    ├── potato_disease.h5         # Trained Keras/TensorFlow model
    ├── frame.html                # Simple upload + predict UI
    ├── index.html                # Basic static page
    └── style.css                 # Frontend styles
```

---

## Tech Stack

- Python
- TensorFlow / Keras
- FastAPI
- Pillow (PIL)
- NumPy
- HTML/CSS/JavaScript

---

## Model Classes

The backend prediction service returns one of:

- `Early_Blight`
- `Healthy`
- `Late_Blight`

---

## Setup Instructions

### 1) Clone the repository

```bash
git clone https://github.com/sabigya-adhikari/Potato_disease_detection.git
cd Potato_disease_detection
```

### 2) Create and activate virtual environment

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
source .venv/bin/activate
```

### 3) Install dependencies

```bash
pip install fastapi uvicorn tensorflow pillow numpy python-multipart streamlit
```

---

## Run the FastAPI Backend

From the `frontend` folder:

```bash
cd frontend
uvicorn app:app --reload
```

Backend runs at:

- `http://127.0.0.1:8000`
- Swagger docs: `http://127.0.0.1:8000/docs`

---

## Use the Frontend Page

Open `frontend/frame.html` in your browser and upload a potato leaf image.  
The page calls the backend `POST /predict` endpoint and displays:

- predicted class
- confidence score

---

## API Reference

### `POST /predict`

**Request:** multipart form-data with one file field named `file`  
**Response:**

```json
{
  "class": "Early_Blight",
  "confidence": 97.31
}
```

---

## Dataset Notes

- Dataset appears organized by class folders in `datasets/`.
- Typical classes are `Early_Blight`, `Healthy`, and `Late_Blight`.
- If you use your own dataset, keep class folder names consistent with training labels.

---

## Optional: Run Streamlit Prototype

From project root:

```bash
streamlit run web_frame.py
```

---

## Future Improvements

- add `requirements.txt` for reproducible setup
- improve frontend error handling and validation
- add model versioning and experiment tracking
- add proper training/inference pipelines
- add tests for API endpoints

---

## Author

Sabigya Adhikari
