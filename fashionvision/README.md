# FashionVision

FashionVision contains the Fashion-MNIST data pipeline, CNN training and
evaluation tools, and a Streamlit image-classification interface.

## Setup (Windows PowerShell)

From the `fashionvision` directory, create and activate a virtual environment,
then install the project dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, run the script with the
environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe .\explore_data.py
```

## Explore the data

Run:

```powershell
python .\explore_data.py
```

The script downloads Fashion-MNIST if needed, reports the image counts and
class distribution for the train, validation, and test splits, and saves a
5-by-5 labeled sample grid to `outputs/samples.png`.

## Data pipeline

`data_loader.py` exposes `load_fashion_mnist()` and `CLASS_NAMES`. It creates a
reproducible, stratified 54,000/6,000 train-validation split from the 60,000
training images, normalizes pixels to `float32` in `[0, 1]`, and reshapes images
to `(N, 28, 28, 1)`. It returns batched `tf.data.Dataset` pipelines with a
batch size of 64 by default. Random rotation, translation, zoom, and horizontal
flip augmentation are applied only to the training dataset.

## Streamlit interface

Run the local classification interface from the project directory:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The interface loads `outputs/best_model.keras`, accepts PNG/JPG/JPEG uploads,
and preprocesses each image for 28-by-28 grayscale Fashion-MNIST prediction.

## Decoupled FastAPI and React app

The project includes a FastAPI backend and a React/Vite frontend:

```text
fashionvision/
├── backend/       FastAPI API and TensorFlow inference
├── frontend/      React + Vite JavaScript interface
└── outputs/       Saved model and evaluation artifacts
```

### Run the backend

From the project directory:

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000
```

Backend endpoints:

- `GET /health` - service and model status
- `GET /model-info` - dataset, model, parameter and class information
- `POST /predict` - multipart upload containing `file` and optional `invert`

### Run the frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev -- --port 5173
```

Open `http://localhost:5173`. Copy `.env.example` to `.env` if a different API
base URL is required.
