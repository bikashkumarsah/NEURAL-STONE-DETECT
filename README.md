# Neural Stone Detection

Full-stack kidney stone detection project built with Faster R-CNN, Flask, and React. The repository includes the training artifacts, a Flask inference API, and a React frontend for uploading scan images and reviewing detections with bounding-box overlays.

## Highlights

- Faster R-CNN with a ResNet-50 backbone for kidney stone localization
- Flask API for inference, health checks, and model metadata
- React frontend for upload, preview, threshold control, and result review
- Saved model weights and training history under `kaggle_training/`

## Model Snapshot

Training history from `kaggle_training/results/rcnn_training_history.json` reports the following validation metrics:

| Metric | Value |
| --- | ---: |
| Precision | 72.9% |
| Recall | 74.4% |
| F1 score | 73.6% |
| True positives | 416 |
| False positives | 155 |
| False negatives | 143 |

Additional training details:

- Epochs: 50
- Final training loss: 0.0993
- Final validation loss: 0.2742

## Project Structure

```text
neural stone detect/
├── backend/                       # Flask inference API
│   ├── app.py
│   ├── requirements.txt
│   └── uploads/
├── kaggle_training/               # Training code, saved weights, and results
│   ├── models/
│   ├── results/
│   ├── rcnn_model.py
│   └── requirements.txt
├── kidney-stone-detection-app/    # React frontend
│   ├── public/
│   ├── src/
│   ├── package.json
│   └── package-lock.json
├── train/                         # Training split
├── valid/                         # Validation split
├── test/                          # Test split
├── LICENSE
└── README.md
```

## Tech Stack

- Model and training: PyTorch, torchvision, OpenCV, Pillow
- Backend: Flask, Flask-CORS
- Frontend: React, plain CSS

## Run Locally

### 1. Start the backend

```bash
cd backend
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
export PORT=5004          # Windows PowerShell: $env:PORT=5004
python app.py
```

The backend loads the trained model from `kaggle_training/models/best_rcnn_model.pth` when it is available.

### 2. Start the frontend

```bash
cd kidney-stone-detection-app
npm install
cp .env.example .env     # Optional: adjust API URL if needed
npm start
```

By default the frontend expects the API at `http://localhost:5004`.

### 3. Open the app

- Frontend: `http://localhost:3000`
- API health check: `http://localhost:5004/`
- Model info: `http://localhost:5004/model-info`

## API Endpoints

| Method | Route | Description |
| --- | --- | --- |
| `GET` | `/` | Health check |
| `POST` | `/predict` | Run inference on a multipart image upload |
| `POST` | `/predict-base64` | Run inference on a base64 encoded image |
| `GET` | `/model-info` | Return model metadata and defaults |

Example request:

```bash
curl -X POST "http://localhost:5004/predict" \
  -F "image=@/absolute/path/to/image.png" \
  -F "confidence=0.5"
```

## Training

To retrain the model:

```bash
cd kaggle_training
pip install -r requirements.txt
python rcnn_model.py
```

Expected artifacts:

- `kaggle_training/models/best_rcnn_model.pth`
- `kaggle_training/results/rcnn_training_history.json`
- `kaggle_training/results/rcnn_training_curves.png`

## Notes

- Set `REACT_APP_API_URL` in the frontend if your API runs on a different host or port.
- `backend/uploads/`, `.DS_Store`, build output, and local environment files are ignored in git.

## Medical Disclaimer

This project is for research and educational use only. It is not a clinical diagnosis tool and must not be used as a substitute for professional medical judgment.

## License

This project is licensed under the MIT License. See `LICENSE` for details.
