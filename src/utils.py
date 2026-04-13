"""
Zajednicke konstante i pomocne funkcije za sve skripte.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error

# Putanje - relativno od src/ direktorijuma
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
FIGURES_DIR = DATA_DIR / 'figures'
FIGURES_DIR.mkdir(exist_ok=True)

# Boje za grafike (nacionalne boje svake zemlje)
COLORS = {'Italy': '#009246', 'Spain': '#AA151B', 'Greece': '#0D5EAF'}
COUNTRY_ORDER = ['Italy', 'Spain', 'Greece']


def evaluate_model(actual, predicted):
    """Izracunava MAE, RMSE i MAPE za evaluaciju prognoza."""
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}


def load_modeling_data():
    """Ucitava podatke pripremljene u EDA fazi (tourism_nights_for_modeling.csv)."""
    return pd.read_csv(DATA_DIR / 'tourism_nights_for_modeling.csv',
                       index_col='date', parse_dates=True)
