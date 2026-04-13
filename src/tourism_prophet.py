# %%
"""
Prophet modelovanje i prognoziranje - Turisticka nocenja

Koristimo Meta/Facebook Prophet sa multiplikativnom sezonalnoscu
i dodatnom mesecnom Fourier komponentom. Prophet automatski detektuje
changepoint-ove u trendu (ukljucujuci COVID-19 pad).
"""

# %%
# Ucitavanje biblioteka i konfiguracija
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='prophet')
warnings.filterwarnings('ignore', category=DeprecationWarning, module='prophet')

# Prophet biblioteka - moze biti instalirana kao 'prophet' ili starije 'fbprophet'
try:
    from prophet import Prophet
    HAS_PROPHET = True
except ImportError:
    try:
        from fbprophet import Prophet
        HAS_PROPHET = True
    except ImportError:
        HAS_PROPHET = False
        print("Napomena: Prophet nije instaliran. Pokrenite: pip install prophet")

from utils import DATA_DIR, FIGURES_DIR, COLORS, COUNTRY_ORDER, evaluate_model, load_modeling_data

plt.style.use('seaborn-v0_8-whitegrid')


# %%
# Priprema podataka za Prophet
def prepare_prophet_data(series):
    """
    Priprema podatke u formatu koji Prophet ocekuje:
    - ds: kolona sa datumima
    - y: kolona sa vrednostima

    Prophet zahteva ove specificne nazive kolona.
    """
    df_prophet = pd.DataFrame({
        'ds': series.index,
        'y': series.values
    }).reset_index(drop=True)
    return df_prophet


def train_test_split(df_prophet, test_months=24):
    """Deli podatke na train i test set."""
    train = df_prophet[:-test_months].copy()
    test = df_prophet[-test_months:].copy()
    return train, test


# %%
# Modelovanje i evaluacija
def fit_prophet(train, yearly_seasonality=True, weekly_seasonality=False,
                changepoint_prior_scale=0.05, seasonality_prior_scale=10):
    """
    Fituje Prophet model sa podesenim hiperparametrima.

    Parametri:
    - yearly_seasonality: godisnja sezonalnost (kriticno za turizam)
    - weekly_seasonality: nedeljna sezonalnost (iskljuceno za mesecne podatke)
    - changepoint_prior_scale: fleksibilnost trenda (veca vrednost = fleksibilniji)
    - seasonality_prior_scale: jacina sezonalnosti
    - seasonality_mode: 'multiplicative' je bolji kada sezonalnost raste sa trendom
    """
    model = Prophet(
        yearly_seasonality=yearly_seasonality,
        weekly_seasonality=weekly_seasonality,
        daily_seasonality=False,
        changepoint_prior_scale=changepoint_prior_scale,
        seasonality_prior_scale=seasonality_prior_scale,
        seasonality_mode='multiplicative',
        interval_width=0.95  # 95% interval poverenja
    )

    # Dodajemo mesecnu sezonalnost za finiju granularnost
    model.add_seasonality(name='monthly', period=30.5, fourier_order=5)

    model.fit(train)
    return model


# %%
# Vizualizacija rezultata
def plot_prophet_results(model, forecast, train, test, country, metrics):
    """Kreira grafikon sa rezultatima Prophet modela."""
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # Gornji grafikon: Istorijski podaci + predikcije
    ax1 = axes[0]
    
    # Poslednje 3 godine train podataka
    train_recent = train[train['ds'] >= train['ds'].max() - pd.DateOffset(years=3)]
    ax1.plot(train_recent['ds'], train_recent['y'] / 1e6, 
             color=COLORS[country], linewidth=1.2, alpha=0.7, label='Train podaci')
    
    # Test podaci (stvarne vrednosti)
    ax1.plot(test['ds'], test['y'] / 1e6, 
             color=COLORS[country], linewidth=2, label='Stvarne vrednosti')
    
    # Prophet predikcije
    test_forecast = forecast[forecast['ds'].isin(test['ds'])]
    ax1.plot(test_forecast['ds'], test_forecast['yhat'] / 1e6, 
             color='black', linestyle='--', linewidth=2, label='Prophet predikcije')
    
    # Interval poverenja
    ax1.fill_between(test_forecast['ds'], 
                     test_forecast['yhat_lower'] / 1e6,
                     test_forecast['yhat_upper'] / 1e6,
                     color='gray', alpha=0.2)
    
    ax1.axvline(x=test['ds'].iloc[0], color='gray', linestyle=':', alpha=0.5)
    ax1.set_ylabel('Nocenja (milioni)')
    ax1.set_title(f'{country} - Prophet model | MAPE: {metrics["MAPE"]:.2f}%', 
                  fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Donji grafikon: Prognoza za buducnost
    ax2 = axes[1]
    
    # Samo buduca prognoza (posle test perioda)
    future_forecast = forecast[forecast['ds'] > test['ds'].max()]
    
    if len(future_forecast) > 0:
        ax2.plot(future_forecast['ds'], future_forecast['yhat'] / 1e6, 
                 color='darkred', linewidth=2, marker='o', markersize=4, 
                 label='Prognoza (12 meseci)')
        ax2.fill_between(future_forecast['ds'],
                         future_forecast['yhat_lower'] / 1e6,
                         future_forecast['yhat_upper'] / 1e6,
                         color='red', alpha=0.2, label='95% interval poverenja')
    
    # Dodajemo poslednje istorijske podatke
    recent_history = pd.concat([train[-12:], test])
    ax2.plot(recent_history['ds'], recent_history['y'] / 1e6, 
             color=COLORS[country], linewidth=1.5, label='Istorijski podaci')
    
    ax2.set_xlabel('Datum')
    ax2.set_ylabel('Nocenja (milioni)')
    ax2.set_title(f'{country} - 12-mesecna prognoza', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'06_prophet_forecast_{country.lower()}.png', 
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def plot_components(model, forecast, country):
    """
    Kreira grafikon sa komponentama Prophet modela.
    Prikazuje trend i sezonske komponente odvojeno.
    """
    fig = model.plot_components(forecast)
    fig.set_size_inches(14, 10)
    plt.suptitle(f'{country} - Prophet komponente', fontsize=14, 
                 fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'07_prophet_components_{country.lower()}.png', 
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


# %%
# Glavna analiza
def run_prophet_analysis():
    """
    Glavna funkcija koja pokrece Prophet analizu za sve tri zemlje.

    Za svaku zemlju:
    1. Priprema podatke u Prophet formatu
    2. Fituje model na train podacima
    3. Evaluira na test setu
    4. Generise 12-mesecnu prognozu
    5. Poredi sa SARIMA rezultatima
    """
    if not HAS_PROPHET:
        print("Greska: Prophet nije dostupan. Instalirajte sa: pip install prophet")
        return None, None
    
    print("\n" + "=" * 70)
    print("PROPHET MODELOVANJE I PROGNOZIRANJE")
    print("=" * 70)
    
    # Ucitavanje podataka
    df = load_modeling_data()
    print(f"\nUcitano {len(df)} opservacija")
    
    results_summary = []
    all_forecasts = {}
    
    for country in COUNTRY_ORDER:
        print(f"\n{'='*50}")
        print(f"{country.upper()}")
        print(f"{'='*50}")
        
        series = df[country].dropna()
        df_prophet = prepare_prophet_data(series)
        
        # Podela na train/test
        train, test = train_test_split(df_prophet, test_months=24)
        print(f"\nTrain: {train['ds'].min().strftime('%Y-%m')} - " + 
              f"{train['ds'].max().strftime('%Y-%m')} ({len(train)} meseci)")
        print(f"Test: {test['ds'].min().strftime('%Y-%m')} - " + 
              f"{test['ds'].max().strftime('%Y-%m')} ({len(test)} meseci)")
        
        # Fitovanje modela
        print("\nFitovanje Prophet modela...")
        model = fit_prophet(train)
        
        # Kreiranje buducih datuma za prognozu (test + 12 meseci)
        future = model.make_future_dataframe(periods=len(test) + 12, freq='MS')
        forecast = model.predict(future)
        
        # Predikcije na test setu
        test_predictions = forecast[forecast['ds'].isin(test['ds'])]['yhat'].values

        # Cuvanje test predikcija (za Diebold-Mariano test)
        test_preds_df = pd.DataFrame({
            'date': test['ds'].values,
            'actual': test['y'].values,
            'predicted': test_predictions
        })
        test_preds_df.to_csv(DATA_DIR / f'prophet_test_predictions_{country.lower()}.csv', index=False)

        # Metrike evaluacije
        metrics = evaluate_model(test['y'].values, test_predictions)
        print(f"\nMetrike na test setu:")
        print(f"   MAE: {metrics['MAE']/1e6:.2f}M nocenja")
        print(f"   RMSE: {metrics['RMSE']/1e6:.2f}M nocenja")
        print(f"   MAPE: {metrics['MAPE']:.2f}%")
        
        # Detekcija changepoint-ova (tacke promene trenda)
        changepoints = model.changepoints
        print(f"\nDetektovani changepoint-ovi: {len(changepoints)}")
        if len(changepoints) > 0:
            # Prikazujemo poslednjih 5
            significant = changepoints[-5:]
            for cp in significant:
                print(f"   - {cp.strftime('%Y-%m')}")
        
        # Refitovanje na celom datasetu
        print("\nRefitovanje na celom datasetu...")
        full_model = fit_prophet(df_prophet)
        future_full = full_model.make_future_dataframe(periods=12, freq='MS')
        forecast_full = full_model.predict(future_full)
        
        # 12-mesecna prognoza
        future_forecast = forecast_full[forecast_full['ds'] > df_prophet['ds'].max()]
        
        print(f"\nPROGNOZA ZA NAREDNIH 12 MESECI:")
        for _, row in future_forecast.iterrows():
            print(f"   {row['ds'].strftime('%b %Y')}: {row['yhat']/1e6:.1f}M " + 
                  f"({row['yhat_lower']/1e6:.1f}M - {row['yhat_upper']/1e6:.1f}M)")
        
        # Vizualizacije
        plot_prophet_results(model, forecast, train, test, country, metrics)
        print(f"\nGrafik sacuvan: 06_prophet_forecast_{country.lower()}.png")
        
        plot_components(full_model, forecast_full, country)
        print(f"Komponente sacuvane: 07_prophet_components_{country.lower()}.png")
        
        # Cuvanje rezultata
        results_summary.append({
            'Country': country,
            'Model': 'Prophet',
            'MAE_millions': metrics['MAE'] / 1e6,
            'RMSE_millions': metrics['RMSE'] / 1e6,
            'MAPE': metrics['MAPE'],
            'Changepoints': len(changepoints)
        })
        
        all_forecasts[country] = {
            'forecast': future_forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']],
            'components': forecast_full[['ds', 'trend', 'yearly', 'monthly']]
        }
    
    # Sazetak rezultata
    print("\n" + "=" * 70)
    print("SAZETAK PROPHET REZULTATA")
    print("=" * 70)
    
    results_df = pd.DataFrame(results_summary)
    print("\nRezultati Prophet modela:")
    print(results_df.to_string(index=False))

    # Cuvanje Prophet rezultata
    results_df.to_csv(DATA_DIR / 'prophet_results_summary.csv', index=False)
    
    # Cuvanje prognoza (sa intervalima poverenja)
    prophet_forecasts = pd.DataFrame()
    for country in COUNTRY_ORDER:
        fc = all_forecasts[country]['forecast'].set_index('ds')
        prophet_forecasts[f"{country}_prophet"] = fc['yhat']
        prophet_forecasts[f"{country}_lower"] = fc['yhat_lower']
        prophet_forecasts[f"{country}_upper"] = fc['yhat_upper']
    prophet_forecasts.to_csv(DATA_DIR / 'prophet_forecasts_12months.csv')
    
    print(f"\nRezultati sacuvani:")
    print(f"   - prophet_results_summary.csv")
    print(f"   - prophet_forecasts_12months.csv")
    
    print("PROPHET ANALIZA ZAVRSENA!")
    return results_df, all_forecasts


if __name__ == '__main__':
    results, forecasts = run_prophet_analysis()

# %%
