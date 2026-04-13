"""
Napredna analiza - Turisticka nocenja

Dopuna osnovnih modela (SARIMA, Prophet, XGBoost) sa:
- Expanding Window CV za robustniju evaluaciju
- Optuna hyperparameter tuning za XGBoost
- Kvantilna regresija za confidence intervals
- Diebold-Mariano test za formalno poredjenje tacnosti modela
"""

import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='xgboost')

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from scipy import stats
from tourism_xgboost import create_features, recursive_forecast

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except ImportError:
    HAS_OPTUNA = False

from utils import DATA_DIR, FIGURES_DIR, COLORS, COUNTRY_ORDER, load_modeling_data


# --- Pomocne funkcije ---


def _safe_mape(actual, predicted):
    """MAPE koji preskace nulte vrednosti (npr. COVID april 2020)."""
    actual, predicted = np.array(actual), np.array(predicted)
    mask = actual != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100


# --- 1. Expanding Window Cross-Validation ---

def expanding_window_cv(series, model_func, min_train_size=120, step=12, horizon=12):
    """
    CV koji postuje vremenski redosled - train se stalno siri, test je uvek
    sledecih `horizon` meseci. Nikad ne koristimo buduce podatke za predikciju.
    """
    results = []
    n = len(series)

    for fold, train_end in enumerate(range(min_train_size, n - horizon, step), 1):
        train = series[:train_end]
        test = series[train_end:train_end + horizon]
        if len(test) < horizon:
            break

        try:
            predictions = model_func(train, horizon)
            results.append({
                'fold': fold,
                'train_end': train.index[-1],
                'test_start': test.index[0],
                'MAE': mean_absolute_error(test, predictions),
                'RMSE': np.sqrt(mean_squared_error(test, predictions)),
                'MAPE': _safe_mape(test.values, predictions),
            })
        except Exception as e:
            print(f"   Fold {fold} neuspesan: {e}")

    return pd.DataFrame(results)


# --- 2. Optuna hyperparameter tuning ---

def _optuna_objective(trial, X_train, y_train, X_val, y_val):
    """Jedna iteracija Optuna pretrage - trenira XGBoost sa predlozenim parametrima."""
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 500),
        'max_depth': trial.suggest_int('max_depth', 3, 8),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True),
        'early_stopping_rounds': 50,
    }
    model = XGBRegressor(**params, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    return mean_absolute_percentage_error(y_val, model.predict(X_val)) * 100


def tune_xgboost(series, n_trials=30, val_months=24):
    """Trazi najbolje XGBoost parametre koristeci Optuna Bayesian optimizaciju."""
    if not HAS_OPTUNA:
        print("   Optuna nije instalirana, preskacemo tuning.")
        return {}

    df = create_features(series.to_frame('y'), 'y')
    feature_cols = [c for c in df.columns if c != 'y']
    X, y = df[feature_cols], df['y']

    # poslednji val_months meseci za validaciju
    X_tr, X_val = X[:-val_months], X[-val_months:]
    y_tr, y_val = y[:-val_months], y[-val_months:]

    study = optuna.create_study(direction='minimize')
    study.optimize(
        lambda trial: _optuna_objective(trial, X_tr, y_tr, X_val, y_val),
        n_trials=n_trials, show_progress_bar=False,
    )
    return study.best_params


# --- 3. XGBoost Confidence Intervals (kvantilna regresija) ---

def xgboost_confidence_intervals(series, horizon=12, alpha=0.05):
    """
    Trenira tri XGBoost modela za kvantile 2.5%, 50%, 97.5% da bi
    se dobio 95% interval poverenja oko prognoze.
    """
    df = create_features(series.to_frame('y'), 'y')
    feature_cols = [c for c in df.columns if c != 'y']
    X, y = df[feature_cols], df['y']

    quantiles = [alpha / 2, 0.5, 1 - alpha / 2]
    all_preds = {}

    for q in quantiles:
        model = XGBRegressor(
            objective='reg:quantileerror', quantile_alpha=q,
            n_estimators=500, max_depth=6, learning_rate=0.05,
            random_state=42, n_jobs=-1,
        )
        model.fit(X, y)

        preds = recursive_forecast(model, df, feature_cols, steps=horizon)
        all_preds[q] = preds

    # datumi prognoze
    dates = pd.date_range(
        start=series.index[-1] + pd.DateOffset(months=1),
        periods=horizon, freq='MS',
    )

    lower = np.array(all_preds[alpha / 2])
    median = np.array(all_preds[0.5])
    upper = np.array(all_preds[1 - alpha / 2])

    # kvantilni modeli ponekad daju nekonzistentne granice, korigujemo
    lower = np.minimum(lower, median)
    upper = np.maximum(upper, median)

    return pd.DataFrame(
        {'lower': lower, 'median': median, 'upper': upper},
        index=pd.Index(dates, name='date'),
    )


# --- 4. Diebold-Mariano test ---

def diebold_mariano_test(actual, pred1, pred2, h=1, criterion='MSE'):
    """
    Testira da li se dva modela statisticki znacajno razlikuju u tacnosti.

    H0: oba modela imaju istu prediktivnu tacnost (MSE1 = MSE2)
    H1: razlicita tacnost

    Pozitivan DM stat znaci da je prvi model losiji.
    Koristi Newey-West HAC korekciju za autokorelaciju u greskama.

    Ref: Diebold & Mariano (1995), Comparing Predictive Accuracy.
    """
    actual, pred1, pred2 = np.array(actual), np.array(pred1), np.array(pred2)

    e1 = actual - pred1
    e2 = actual - pred2

    if criterion == 'MSE':
        d = e1**2 - e2**2
    elif criterion == 'MAE':
        d = np.abs(e1) - np.abs(e2)
    else:
        raise ValueError("criterion mora biti 'MSE' ili 'MAE'")

    n = len(d)
    d_mean = np.mean(d)

    # varijansa sa HAC korekcijom (Newey-West)
    gamma_0 = np.var(d)
    gamma_sum = sum(np.cov(d[:-k], d[k:])[0, 1] for k in range(1, h))
    var_d = gamma_0 + 2 * gamma_sum if h > 1 else gamma_0

    if var_d <= 0:
        return np.nan, np.nan

    dm_stat = d_mean / np.sqrt(var_d / n)
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return dm_stat, p_value


# --- Glavna funkcija ---

def run_advanced_analysis():
    """Pokrece sve napredne analize za svaku zemlju + DM test na kraju."""

    print("\n" + "=" * 70)
    print("NAPREDNA ANALIZA")
    print("=" * 70)

    df = load_modeling_data()
    df = df.asfreq('MS')

    results = {}

    for country in COUNTRY_ORDER:
        print(f"\n{'='*50}")
        print(f"{country.upper()}")
        print(f"{'='*50}")

        series = df[country].dropna()

        # -- Expanding Window CV --
        print("\n1. Expanding Window Cross-Validation:")

        def naive_func(train, horizon):
            """Seasonal naive: isti mesec prosle godine."""
            if len(train) > horizon + 12:
                return train.values[-horizon - 12:-12]
            return train.values[-horizon:]

        def xgb_func(train, horizon):
            """XGBoost sa feature engineering-om."""
            feat_df = create_features(train.to_frame('y'), 'y')
            cols = [c for c in feat_df.columns if c != 'y']
            model = XGBRegressor(
                n_estimators=200, max_depth=6, learning_rate=0.05,
                random_state=42, n_jobs=-1)
            model.fit(feat_df[cols], feat_df['y'], verbose=False)
            return recursive_forecast(model, feat_df, cols, steps=horizon)

        cv_naive = expanding_window_cv(series, naive_func)
        cv_xgb = expanding_window_cv(series, xgb_func)

        if not cv_naive.empty:
            print(f"   Seasonal Naive: MAPE {cv_naive['MAPE'].mean():.1f}% "
                  f"(+/-{cv_naive['MAPE'].std():.1f}%), {len(cv_naive)} foldova")
        if not cv_xgb.empty:
            print(f"   XGBoost:        MAPE {cv_xgb['MAPE'].mean():.1f}% "
                  f"(+/-{cv_xgb['MAPE'].std():.1f}%), {len(cv_xgb)} foldova")

        # -- Optuna tuning --
        print("\n2. Hyperparameter Tuning (Optuna):")
        best_params = tune_xgboost(series, n_trials=30)
        if best_params:
            print("   Najbolji parametri:")
            for k, v in list(best_params.items())[:5]:
                print(f"      {k}: {v:.4f}" if isinstance(v, float) else f"      {k}: {v}")

        # -- Confidence Intervals --
        print("\n3. XGBoost Confidence Intervals:")
        try:
            ci = xgboost_confidence_intervals(series, horizon=12)
            print("   Prvih 3 meseca (95% CI):")
            for date, row in ci.head(3).iterrows():
                print(f"      {date.strftime('%b %Y')}: {row['median']/1e6:.1f}M "
                      f"({row['lower']/1e6:.1f}M - {row['upper']/1e6:.1f}M)")
            print("      ...")
            ci.to_csv(DATA_DIR / f'xgboost_ci_{country.lower()}.csv')
        except Exception as e:
            print(f"   Greska: {e}")

        results[country] = {'cv_xgb': cv_xgb, 'best_params': best_params}

    # -- Diebold-Mariano test (koristi sacuvane test predikcije iz sva tri modela) --
    print("\n" + "=" * 70)
    print("4. DIEBOLD-MARIANO TEST")
    print("=" * 70)

    pairs = [
        ('SARIMA vs XGBoost', 'sarima', 'xgboost'),
        ('SARIMA vs Prophet', 'sarima', 'prophet'),
        ('Prophet vs XGBoost', 'prophet', 'xgboost'),
    ]

    print("\n   Test na stvarnim predikcijama sa test seta (MSE kriterijum):")
    print("   +-----------+---------------------+----------+-----------+")
    print("   | Zemlja    | Poredjenje          | DM stat  | p-vredn.  |")
    print("   +-----------+---------------------+----------+-----------+")

    for country in COUNTRY_ORDER:
        cl = country.lower()
        for label, m1, m2 in pairs:
            try:
                d1 = pd.read_csv(DATA_DIR / f'{m1}_test_predictions_{cl}.csv')
                d2 = pd.read_csv(DATA_DIR / f'{m2}_test_predictions_{cl}.csv')
                dm, pv = diebold_mariano_test(
                    d1['actual'].values, d1['predicted'].values, d2['predicted'].values,
                    h=3)  # HAC korekcija kratkorocne autokorelacije
                sig = "***" if pv < 0.01 else "**" if pv < 0.05 else "*" if pv < 0.1 else ""
                print(f"   | {country:9} | {label:19} | {dm:8.3f} | {pv:7.4f} {sig:3}|")
            except FileNotFoundError:
                print(f"   | {country:9} | {label:19} |      N/A |       N/A |")

    print("   +-----------+---------------------+----------+-----------+")
    print("   Pozitivan DM stat => prvi model losiji. HAC korekcija h=3.")
    print("   *** p<0.01, ** p<0.05, * p<0.1")

    print("\n" + "=" * 70)
    print("NAPREDNA ANALIZA ZAVRSENA!")
    print("=" * 70)

    return results


if __name__ == '__main__':
    run_advanced_analysis()
