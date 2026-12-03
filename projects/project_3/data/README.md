
# DataPilot AI — Dataset Documentation

## 1. California Housing Dataset

### Overview

The California Housing dataset is a structured regression
dataset derived from the 1990 California census. It is used
as a benchmark for evaluating the regression capabilities
of DataPilot AI.

### Dataset Source

- Provider: Scikit-learn
- Original source: 1990 California census
- Acquisition method: sklearn.datasets.fetch_california_housing
- Documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html

### Dataset Characteristics

| Property | Value |
|---|---|
| Observations | 20,640 |
| Input features | 8 |
| Target variables | 1 |
| Total columns | 9 |
| Missing values | 0 |
| File format | CSV |
| File size | Approximately 1.8 MB |
| Machine learning task | Regression |
| Target variable | MedHouseVal |

### Feature Description

| Feature | Description |
|---|---|
| MedInc | Median income in the block group |
| HouseAge | Median house age |
| AveRooms | Average rooms per household |
| AveBedrms | Average bedrooms per household |
| Population | Block group population |
| AveOccup | Average household occupancy |
| Latitude | Geographic latitude |
| Longitude | Geographic longitude |
| MedHouseVal | Median house value in units of $100,000 |

### Dataset Acquisition

Run the following command from the project root:

```bash
uv run python scripts/load_dataset.py
```

The dataset is saved to:

`data/raw/california_housing.csv`

### Intended Use

The dataset will be used to train and evaluate:

- Linear Regression
- Ridge Regression
- Random Forest Regression

Model performance will be evaluated using R-squared,
Mean Absolute Error, Root Mean Squared Error, and
residual analysis.

### Limitations

The dataset represents historical census information and
does not reflect current California housing prices.
Observations represent census block groups rather than
individual properties.

The dataset also contains capped target values, which
should be considered when interpreting model performance.

## 2. IBM Telco Customer Churn Dataset

The IBM Telco Customer Churn dataset is proposed as the
classification benchmark. Its documentation will be
completed following dataset acquisition.
