# Melbourne House Price Predictor

A machine learning model that predicts Melbourne house sale prices, served as a live web app and REST API.

**Live demo:** https://melbourne-house-price-predictor.onrender.com
(free hosting - the first load can take up to a minute while the server wakes up)

![App screenshot](images/app.png)

## Results
| Model | MAE | Typical error (MAPE) | R² |
| --- | --- | --- | --- |
| Baseline (suburb median price) | $349,698 | 38.3% | 0.28 |
| Linear regression | $266,361 | 22.1% | -13.3 |
| **XGBoost** | **$168,616** | **14.8%** | **0.81** |

XGBoost cut the error by **52%** compared with the suburb-median baseline. The median error per home is about 11-12%.

## Key findings
1. **Distance to the CBD is the biggest driver, even though it looked weak at first.** Its straight-line correlation with price is only -0.16, but it is the model's most important feature. The effect is curved: prices drop fast in the first 10-15 km, then flatten. XGBoost captures that, a straight line can't.
2. **Location beats size.** Distance, suburb, land size and property type matter more than the number of rooms or bathrooms.
3. **The model under-prices luxury homes.** Error is highest for the priciest 25% of homes (14.3%). $3M+ homes are rare in the data and often get their value from things not recorded, like views or renovations.
4. **Linear regression broke on unusual inputs.** It beat the baseline on average error, but a few extreme predictions gave it an R² of -13 - a good example of why linear models extrapolate badly and tree models don't.

## Data
- [Melbourne Housing Snapshot](https://www.kaggle.com/datasets/dansbecker/melbourne-housing-snapshot): 13,580 sales from 2016-2017
- Predictions reflect 2016-2017 prices, not today's market

## How it was built
1. **EDA** (`notebooks/01_eda.ipynb`) - missing values, price distribution, correlations, data quality checks
2. **Cleaning** - dropped BuildingArea (47.5% missing) and Bedroom2 (matched Rooms in 95% of rows); treated Landsize = 0 as missing for houses only (84% of zero land sizes were units, where shared land makes 0 genuine); treated YearBuilt before 1850 as typos
3. **Modelling** (`notebooks/02_modelling.ipynb`) - 80/20 train/test split, scikit-learn pipeline with median imputation + missing flags, one-hot encoding, target encoding for 314 suburbs, and a log-price target; compared a baseline, Ridge regression and XGBoost
4. **API** (`app/main.py`) - FastAPI service with input validation. Users pick a suburb and the app fills in its region and distance to the CBD from a lookup table
5. **Deployment** - Docker image with pinned library versions, deployed on Render from GitHub

## API
Interactive docs: https://melbourne-house-price-predictor.onrender.com/docs

```bash
curl -X POST https://melbourne-house-price-predictor.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"suburb": "Brunswick", "type": "h", "rooms": 3, "bathroom": 1, "car": 1, "landsize": 450, "year_built": 1950}'
```

## Run it yourself
```bash
pip install -r requirements.txt
python scripts/download_data.py
python scripts/build_suburb_lookup.py
python -m uvicorn app.main:app --reload
```
Or with Docker:
```bash
docker build -t house-price-api .
docker run --rm -p 8000:8000 house-price-api
```

## Tech
Python · pandas · scikit-learn · XGBoost · FastAPI · Docker · Render · Git

## What I'd improve next
- Retrain on recent sales so predictions reflect today's market
- Add features that explain luxury prices (e.g. distance to the beach or train stations)
- Tune XGBoost with cross-validation
