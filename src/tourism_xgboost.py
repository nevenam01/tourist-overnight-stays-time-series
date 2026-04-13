"""
XGBoost modelovanje i prognoziranje - Turisticka nocenja

XGBoost pristup vremenskim serijama: umesto direktnog modelovanja serije,
kreiramo 31 feature pomocu lag-ova, rolling statistika, sezonskih indikatora
i COVID markera, pa treniramo gradient boosting regresiju.

Kljucna razlika u odnosu na SARIMA/Prophet - ovde sami biramo sta model vidi.
# %%
"""

# %%
# Ucitavanje biblioteka i konfiguracija
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='xgboost')
warnings.filterwarnings('ignore', category=DeprecationWarning, module='xgboost')

# ML biblioteke
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_percentage_error

from utils import DATA_DIR, FIGURES_DIR, COLORS, COUNTRY_ORDER, evaluate_model, load_modeling_data

plt.style.use('seaborn-v0_8-whitegrid')


# %%
# Feature engineering
def create_features(df, target_col, lags=None, rolling_windows=None):
    """
    Kreira features za XGBoost model.
    
    Feature grupe:
    1. Lag features - prethodne vrednosti serije
    2. Rolling statistics - pokretni proseci i varijabilnost
    3. Sezonski features - mesec, kvartal, ciklicni encoding
    4. Vremenski trend - linearni trend
    5. COVID indikatori - strukturni prekid
    6. Year-over-year features - poredjenje sa prethodnom godinom
    
    Parametri:
    - df: DataFrame sa podacima
    - target_col: naziv target kolone
    - lags: lista lag perioda
    - rolling_windows: liste velicina prozora za rolling statistike
    
    Vraca DataFrame sa svim features.
    """
    if lags is None:
        lags = [1, 2, 3, 6, 12]
    if rolling_windows is None:
        rolling_windows = [3, 6, 12]

    data = df[[target_col]].copy()
    
    # 1. LAG FEATURES
    # Prethodne vrednosti su cesto najvazniji prediktori
    for lag in lags:
        data[f'lag_{lag}'] = data[target_col].shift(lag)
    
    # 2. ROLLING STATISTICS
    # Pokretne statistike hvataju lokalne trendove
    for window in rolling_windows:
        # shift(1) da izbegnemo data leakage - koristimo samo prethodne vrednosti
        data[f'rolling_mean_{window}'] = data[target_col].shift(1).rolling(window=window).mean()
        data[f'rolling_std_{window}'] = data[target_col].shift(1).rolling(window=window).std()
        data[f'rolling_min_{window}'] = data[target_col].shift(1).rolling(window=window).min()
        data[f'rolling_max_{window}'] = data[target_col].shift(1).rolling(window=window).max()
    
    # 3. SEZONSKI FEATURES
    data['month'] = data.index.month
    data['quarter'] = data.index.quarter
    data['year'] = data.index.year
    
    # Ciklicni encoding za mesec (sinus/kosinus)
    # Ovo omogucava modelu da "razume" da su decembar i januar blizu
    data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
    data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
    
    # Indikatori sezone - binarne promenljive
    data['is_summer'] = (data['month'].isin([6, 7, 8, 9])).astype(int)
    data['is_peak'] = (data['month'].isin([7, 8])).astype(int)  # jul i avgust
    
    # 4. VREMENSKI TREND
    data['months_since_start'] = (data.index.year - data.index.year.min()) * 12 + data.index.month
    
    # 5. COVID INDIKATORI
    # bez ovoga model ne moze da razume zasto su 2020/2021 toliko drugaciji
    data['is_covid'] = ((data.index >= '2020-03-01') & (data.index <= '2021-06-01')).astype(int)
    data['post_covid'] = (data.index >= '2021-07-01').astype(int)
    
    # 6. YEAR-OVER-YEAR FEATURES
    # koliko se prosla godina promenila u odnosu na godinu pre nje
    # (shift da izbegnemo leakage - ne koristimo trenutnu vrednost)
    data['yoy_diff'] = data[target_col].shift(12) - data[target_col].shift(24)
    data['yoy_pct'] = (data[target_col].shift(12) / data[target_col].shift(24)) - 1
    
    # Vrednosti iz prethodnih godina
    data['same_month_last_year'] = data[target_col].shift(12)
    data['same_month_2years_ago'] = data[target_col].shift(24)
    
    # Ciscenje - zamena inf vrednosti i popunjavanje NA
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.ffill().fillna(0)
    
    return data


# %%
# Priprema podataka za treniranje
def prepare_train_test(data, target_col, test_months=24):
    """
    Priprema train/test podatke za XGBoost.
    Uklanja inf vrednosti i vrsi podelu.
    """
    # Ciscenje podataka
    data_clean = data.replace([np.inf, -np.inf], np.nan)
    data_clean = data_clean.dropna()
    
    # Feature kolone (sve osim target)
    feature_cols = [col for col in data_clean.columns if col != target_col]
    
    # Podela na train/test
    train = data_clean[:-test_months]
    test = data_clean[-test_months:]
    
    X_train = train[feature_cols]
    y_train = train[target_col]
    X_test = test[feature_cols]
    y_test = test[target_col]
    
    return X_train, y_train, X_test, y_test, feature_cols


# %%
# Treniranje modela
def train_xgboost(X_train, y_train, use_early_stopping=True):
    """
    Trenira XGBoost model sa podesenim hiperparametrima.

    Kad je use_early_stopping=True (default za evaluaciju):
    - Korak 1: probni fit na 80%/20% podeli da nadjemo optimalni broj stabala
    - Korak 2: finalni fit na celom X_train sa tim brojem stabala
    Ovo sprečava i overfitting (early stopping) i gubitak podataka (refit na 100%).

    Kad je use_early_stopping=False (za finalni forecast model na svim podacima):
    - Direktan fit sa fiksnih 500 stabala
    """
    base_params = dict(
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
    )

    if use_early_stopping:
        # Korak 1: trazimo optimalni broj stabala na validacionom setu
        val_size = max(12, int(len(X_train) * 0.2))
        X_fit, X_val = X_train[:-val_size], X_train[-val_size:]
        y_fit, y_val = y_train[:-val_size], y_train[-val_size:]

        probe = XGBRegressor(**base_params, n_estimators=500, early_stopping_rounds=50)
        probe.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
        best_n = probe.best_iteration + 1

        # Korak 2: finalni model na celom X_train sa optimalnim brojem stabala
        model = XGBRegressor(**base_params, n_estimators=best_n)
        model.fit(X_train, y_train, verbose=False)
        model.n_estimators_optimal = best_n
    else:
        model = XGBRegressor(**base_params, n_estimators=500)
        model.fit(X_train, y_train, verbose=False)
        model.n_estimators_optimal = None

    return model


# %%
# Evaluacija i prognoziranje
def recursive_forecast(model, last_known_data, feature_cols, steps=12):
    """
    Rekurzivna prognoza za buduce periode.
    
    Za svaki korak:
    1. Koristi poslednje poznate features za predikciju
    2. Dodaje predikciju kao novu opservaciju
    3. Azurira features za sledeci korak
    
    Ovo je neophodan pristup jer buduci periodi nemaju poznate lag vrednosti.
    """
    forecasts = []
    current_data = last_known_data.copy()
    
    for step in range(steps):
        # Uzimamo poslednje features
        X_pred = current_data[feature_cols].iloc[[-1]]
        
        # Predikcija
        pred = model.predict(X_pred)[0]
        forecasts.append(pred)
        
        # Kreiramo novi red za sledeci mesec
        next_date = current_data.index[-1] + pd.DateOffset(months=1)
        new_row = pd.DataFrame(index=[next_date])
        
        # Odredjujemo naziv target kolone
        target_col = [col for col in current_data.columns if col not in feature_cols][0]
        new_row[target_col] = pred
        
        # Azuriranje lag features
        for lag in [1, 2, 3, 6, 12]:
            if f'lag_{lag}' in feature_cols:
                if lag == 1:
                    new_row[f'lag_{lag}'] = pred
                else:
                    idx = -lag + 1
                    if idx >= -len(current_data):
                        new_row[f'lag_{lag}'] = current_data[target_col].iloc[idx]
        
        # Azuriranje rolling features (aproksimacija)
        recent_values = list(current_data[target_col].tail(12).values) + [pred]
        for window in [3, 6, 12]:
            if f'rolling_mean_{window}' in feature_cols:
                new_row[f'rolling_mean_{window}'] = np.mean(recent_values[-window:])
                new_row[f'rolling_std_{window}'] = np.std(recent_values[-window:])
                new_row[f'rolling_min_{window}'] = np.min(recent_values[-window:])
                new_row[f'rolling_max_{window}'] = np.max(recent_values[-window:])
        
        # Vremenski features
        new_row['month'] = next_date.month
        new_row['quarter'] = next_date.quarter
        new_row['year'] = next_date.year
        new_row['month_sin'] = np.sin(2 * np.pi * next_date.month / 12)
        new_row['month_cos'] = np.cos(2 * np.pi * next_date.month / 12)
        new_row['is_summer'] = int(next_date.month in [6, 7, 8, 9])
        new_row['is_peak'] = int(next_date.month in [7, 8])
        new_row['months_since_start'] = current_data['months_since_start'].iloc[-1] + 1
        new_row['is_covid'] = 0
        new_row['post_covid'] = 1
        
        # YoY features
        if len(current_data) >= 12:
            same_month_ly = current_data[target_col].iloc[-12]
            new_row['same_month_last_year'] = same_month_ly

        if len(current_data) >= 24:
            same_month_2ya = current_data[target_col].iloc[-24]
            new_row['same_month_2years_ago'] = same_month_2ya
            new_row['yoy_diff'] = same_month_ly - same_month_2ya
            new_row['yoy_pct'] = (same_month_ly / same_month_2ya) - 1 if same_month_2ya != 0 else 0
        else:
            new_row['yoy_diff'] = 0
            new_row['yoy_pct'] = 0
        
        # Dodajemo novi red
        current_data = pd.concat([current_data, new_row])
    
    return forecasts


# %%
# Vizualizacija rezultata
def plot_xgboost_results(train_dates, test_dates, y_test, predictions,
                         forecast_dates, forecasts, country, metrics, feature_importance):
    """Kreira grafikon sa rezultatima XGBoost modela."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    
    # Grafikon 1: Predikcije na test setu
    ax1 = axes[0, 0]
    ax1.plot(test_dates, y_test / 1e6, color=COLORS[country], 
             linewidth=2, label='Stvarne vrednosti')
    ax1.plot(test_dates, predictions / 1e6, color='black', 
             linestyle='--', linewidth=2, label='XGBoost predikcije')
    ax1.set_ylabel('Nocenja (milioni)')
    ax1.set_title(f'{country} - XGBoost | MAPE: {metrics["MAPE"]:.2f}%', 
                  fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # Grafikon 2: 12-mesecna prognoza
    ax2 = axes[0, 1]
    recent = pd.Series(y_test.values[-6:], index=test_dates[-6:])
    ax2.plot(recent.index, recent / 1e6, color=COLORS[country], 
             linewidth=1.5, label='Istorijski')
    ax2.plot(forecast_dates, np.array(forecasts) / 1e6, color='darkred', 
             linewidth=2, marker='o', markersize=5, label='Prognoza')
    ax2.axvline(x=test_dates[-1], color='gray', linestyle=':', alpha=0.5)
    ax2.set_ylabel('Nocenja (milioni)')
    ax2.set_title(f'{country} - 12-mesecna prognoza', fontsize=12, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # Grafikon 3: Feature Importance (Top 15)
    ax3 = axes[1, 0]
    top_features = feature_importance.head(15)
    bars = ax3.barh(top_features['feature'], top_features['importance'], 
                    color=COLORS[country], alpha=0.8)
    ax3.set_xlabel('Vaznost')
    ax3.set_title('Top 15 najvaznijih features', fontsize=12, fontweight='bold')
    ax3.invert_yaxis()
    
    # Grafikon 4: Analiza reziduala
    ax4 = axes[1, 1]
    residuals = (y_test.values - predictions) / 1e6
    ax4.scatter(predictions / 1e6, residuals, color=COLORS[country], alpha=0.6)
    ax4.axhline(y=0, color='red', linestyle='--')
    ax4.set_xlabel('Predikcije (milioni)')
    ax4.set_ylabel('Reziduali (milioni)')
    ax4.set_title('Analiza reziduala', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.suptitle(f'XGBoost model za {country}', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'09_xgboost_{country.lower()}.png', 
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def plot_final_comparison(mape_data):
    """Kreira grupni bar chart za poredjenje svih modela."""
    models = ['Seasonal Naive', 'SARIMA', 'Prophet', 'XGBoost']
    model_colors = ['#888888', '#E69F00', '#56B4E9', '#D55E00']
    countries = list(mape_data.keys())

    x = np.arange(len(countries))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, (model, color) in enumerate(zip(models, model_colors)):
        values = [mape_data[c][model] for c in countries]
        bars = ax.bar(x + i * width, values, width, label=model, color=color, alpha=0.85)
        # Vrednosti iznad stubica
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xlabel('Zemlja')
    ax.set_ylabel('MAPE (%)')
    ax.set_title('Poredjenje modela - MAPE na test setu (24 meseca)',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels(countries)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, max(max(mape_data[c].values()) for c in countries) * 1.15)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '10_final_comparison.png',
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Grafik sacuvan: 10_final_comparison.png")


# %%
# Glavna analiza
def run_xgboost_analysis():
    """
    Glavna funkcija koja pokrece XGBoost analizu za sve tri zemlje.
    
    Za svaku zemlju:
    1. Kreira features
    2. Trenira model na train podacima
    3. Evaluira na test setu
    4. Generise 12-mesecnu prognozu
    5. Poredi sa SARIMA i Prophet rezultatima
    """
    print("XGBOOST MODELOVANJE I PROGNOZIRANJE")
    
    # Ucitavanje podataka
    df = load_modeling_data()
    print(f"\nUcitano {len(df)} opservacija")
    
    results_summary = []
    all_forecasts = {}
    
    for country in COUNTRY_ORDER:
        print(f"\n{'='*50}")
        print(f"{country.upper()}")
        print(f"{'='*50}")
        
        # Kreiranje features
        print("\nKreiranje features...")
        data = create_features(df, country)
        n_features = len([c for c in data.columns if c != country])
        print(f"   Kreirano {n_features} features")
        
        # Train/Test podela
        X_train, y_train, X_test, y_test, feature_cols = prepare_train_test(
            data, country, test_months=24)
        print(f"\nTrain: {len(X_train)} meseci")
        print(f"Test: {len(X_test)} meseci")
        
        # Treniranje modela
        print("\nTreniranje XGBoost modela...")
        model = train_xgboost(X_train, y_train)
        print(f"   Rano zaustavljanje: optimalni broj stabala = {model.n_estimators_optimal}")
        
        # Predikcije na test setu
        predictions = model.predict(X_test)

        # Cuvanje test predikcija (za Diebold-Mariano test)
        test_preds_df = pd.DataFrame({
            'date': X_test.index,
            'actual': y_test.values,
            'predicted': predictions
        })
        test_preds_df.to_csv(DATA_DIR / f'xgboost_test_predictions_{country.lower()}.csv', index=False)

        # Metrike evaluacije
        metrics = evaluate_model(y_test, predictions)
        print(f"\nMetrike na test setu:")
        print(f"   MAE: {metrics['MAE']/1e6:.2f}M nocenja")
        print(f"   RMSE: {metrics['RMSE']/1e6:.2f}M nocenja")
        print(f"   MAPE: {metrics['MAPE']:.2f}%")
        
        # Feature importance
        importance = pd.DataFrame({
            'feature': feature_cols,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 5 najvaznijih features:")
        for _, row in importance.head(5).iterrows():
            print(f"   - {row['feature']}: {row['importance']:.4f}")
        
        # Refitovanje na celom datasetu (bez early stopping za finalni model)
        print("\nRefitovanje na celom datasetu...")
        data_full = create_features(df, country)
        data_full_clean = data_full.dropna()
        X_full = data_full_clean[feature_cols]
        y_full = data_full_clean[country]

        model_full = train_xgboost(X_full, y_full, use_early_stopping=False)
        
        # 12-mesecna prognoza
        print("\nGenerisanje 12-mesecne prognoze...")
        forecasts = recursive_forecast(model_full, data_full_clean, feature_cols, steps=12)
        
        # Datumi prognoze
        last_date = data_full_clean.index[-1]
        forecast_dates = pd.date_range(start=last_date + pd.DateOffset(months=1), 
                                       periods=12, freq='MS')
        
        print(f"\nPROGNOZA ZA NAREDNIH 12 MESECI:")
        for date, value in zip(forecast_dates, forecasts):
            print(f"   {date.strftime('%b %Y')}: {value/1e6:.1f}M nocenja")
        
        # Vizualizacija
        plot_xgboost_results(
            X_train.index, X_test.index, y_test, predictions,
            forecast_dates, forecasts, country, metrics, importance
        )
        print(f"\nGrafik sacuvan: 09_xgboost_{country.lower()}.png")
        
        # Cuvanje rezultata
        results_summary.append({
            'Country': country,
            'Model': 'XGBoost',
            'MAE_millions': metrics['MAE'] / 1e6,
            'RMSE_millions': metrics['RMSE'] / 1e6,
            'MAPE': metrics['MAPE'],
            'N_features': n_features,
            'Best_iteration': model.n_estimators_optimal
        })
        
        all_forecasts[country] = {
            'forecast_dates': forecast_dates,
            'forecasts': forecasts,
            'feature_importance': importance
        }
    
    # Sazetak rezultata
    print("SAZETAK XGBOOST REZULTATA")
    
    results_df = pd.DataFrame(results_summary)
    print("\nRezultati XGBoost modela:")
    print(results_df[['Country', 'MAPE', 'RMSE_millions', 'MAE_millions']].to_string(index=False))
    
    # Finalno poredjenje sva tri modela
    print("FINALNO POREDJENJE: SARIMA vs Prophet vs XGBoost")
    
    try:
        sarima = pd.read_csv(DATA_DIR / 'sarima_results_summary.csv')
        prophet = pd.read_csv(DATA_DIR / 'prophet_results_summary.csv')

        comparison = []
        mape_data = {}  # za vizualizaciju

        for country in COUNTRY_ORDER:
            sarima_mape = sarima[sarima['Country'] == country]['MAPE'].values[0]
            prophet_mape = prophet[prophet['Country'] == country]['MAPE'].values[0]
            xgb_mape = results_df[results_df['Country'] == country]['MAPE'].values[0]

            # Seasonal naive baseline (vrednost istog meseca prosle godine)
            series = df[country].dropna()
            test_vals = series[-24:]
            naive_pred = series[-36:-12].values
            naive_mape = mean_absolute_percentage_error(test_vals, naive_pred) * 100

            # Odredjivanje najboljeg modela
            models = [('SARIMA', sarima_mape), ('Prophet', prophet_mape),
                      ('XGBoost', xgb_mape)]
            best_model = min(models, key=lambda x: x[1])

            comparison.append({
                'Country': country,
                'Seasonal_Naive': f"{naive_mape:.2f}%",
                'SARIMA': f"{sarima_mape:.2f}%",
                'Prophet': f"{prophet_mape:.2f}%",
                'XGBoost': f"{xgb_mape:.2f}%",
                'Best': best_model[0]
            })

            mape_data[country] = {
                'Seasonal Naive': naive_mape,
                'SARIMA': sarima_mape,
                'Prophet': prophet_mape,
                'XGBoost': xgb_mape
            }

        comparison_df = pd.DataFrame(comparison)
        print("\n" + comparison_df.to_string(index=False))

        # Ukupni pobednik
        wins = {'SARIMA': 0, 'Prophet': 0, 'XGBoost': 0}
        for c in comparison:
            wins[c['Best']] += 1

        overall_winner = max(wins, key=wins.get)
        print(f"\nUKUPNI POBEDNIK: {overall_winner} ({wins[overall_winner]}/3 zemlje)")
        print("   (poredjenje medju ML/statistickim modelima; Seasonal Naive prikazan kao benchmark)")

        # Cuvanje finalnog poredjenja
        comparison_df.to_csv(DATA_DIR / 'final_model_comparison.csv', index=False)

        # Vizualizacija - grupni bar chart
        plot_final_comparison(mape_data)

    except FileNotFoundError as e:
        print(f"Napomena: Nedostaju rezultati prethodnih modela: {e}")
    
    # Cuvanje XGBoost rezultata
    results_df.to_csv(DATA_DIR / 'xgboost_results_summary.csv', index=False)
    
    # Cuvanje prognoza
    xgb_forecasts = pd.DataFrame({
        f"{country}_xgboost": all_forecasts[country]['forecasts']
        for country in COUNTRY_ORDER
    }, index=all_forecasts['Italy']['forecast_dates'])
    xgb_forecasts.to_csv(DATA_DIR / 'xgboost_forecasts_12months.csv')
    
    print(f"\nRezultati sacuvani:")
    print(f"   - xgboost_results_summary.csv")
    print(f"   - xgboost_forecasts_12months.csv")
    print(f"   - final_model_comparison.csv")
    
    print("XGBOOST ANALIZA ZAVRSENA!")
    
    return results_df, all_forecasts


if __name__ == '__main__':
    results, forecasts = run_xgboost_analysis()

# %%
