# Housing Price Prediction

A web app that estimates California house prices. It uses a Random Forest model (scikit-learn, 100 trees) served with FastAPI.

## Features

- Web form for entering housing details
- `POST /predict` JSON API
- Dockerfile for containerised deployment

## Project structure

```
├── main.py               # FastAPI app
├── train_model.py        # Trains and saves the model
├── requirements.txt
├── Dockerfile
├── model/
│   ├── model.pkl.xz      # Compressed trained model
│   └── features.pkl      # Feature names
└── templates/
    └── index.html        # Web page
```

## Run locally

Use Python 3.12.

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000. Interactive API docs are at http://127.0.0.1:8000/docs.

## Run with Docker

```bash
docker build -t housing-price .
docker run -p 8000:8000 housing-price
```

Open http://localhost:8000.

## Input features

Each row of the data describes a block group (a small neighbourhood), not a single house.

| Field | Meaning |
|---|---|
| `MedInc` | Median income, in tens of thousands of US dollars |
| `HouseAge` | Median house age in years |
| `AveRooms` | Average rooms per household |
| `AveBedrms` | Average bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average household members |
| `Latitude` | Block group latitude |
| `Longitude` | Block group longitude |

## API example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc":8.3,"HouseAge":41,"AveRooms":6.9,"AveBedrms":1,"Population":322,"AveOccup":2.5,"Latitude":37.88,"Longitude":-122.23}'
```

Response:

```json
{"predicted_price_usd": 424450.25}
```

## Retrain the model

```bash
python train_model.py
```

This downloads the dataset, prints the MAE and R² score, and saves the model in `model/`.

## Limitations

The model is trained on the California Housing dataset, based on the 1990 US census. Its estimates do not reflect current prices or places outside California.

## Author

Tamanna Biswal
