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

## Browser-only React app

The React/Vite frontend runs the TensorFlow.js model entirely in the browser.
No FastAPI backend or Python server is required for classification.

From the project directory:

```powershell
cd frontend
npm install
npm run dev -- --port 5173
```

Open `http://localhost:5173`. The browser loads
`frontend/public/model/model.json` and its weight shard locally.
