"""
SARIMA modelovanje i prognoziranje - Turisticka nocenja

Koristi Box-Jenkins metodologiju: identifikacija parametara pomocu auto_arima,
fitovanje SARIMAX modela, dijagnostika reziduala i 12-mesecna prognoza.

SARIMA(p,d,q)(P,D,Q)m gde je m=12 (mesecni podaci).
Parametri d=1 i D=1 su fiksirani na osnovu EDA analize stacionarnosti.
# %%
"""

# %%
# Ucitavanje biblioteka i konfiguracija
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='statsmodels')
warnings.filterwarnings('ignore', category=DeprecationWarning, module='statsmodels')

# Statisticke biblioteke
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox
from scipy.stats import jarque_bera, probplot, norm
from statsmodels.graphics.tsaplots import plot_acf

# pmdarima za automatsku selekciju parametara (auto_arima)
try:
    import pmdarima as pm
    HAS_PMDARIMA = True
except ImportError:
    HAS_PMDARIMA = False
    print("Napomena: pmdarima nije instaliran. Koristice se rucni parametri.")

# %%
# Konfiguracija putanja i stila
from utils import DATA_DIR, FIGURES_DIR, COLORS, COUNTRY_ORDER, evaluate_model, load_modeling_data

plt.style.use('seaborn-v0_8-whitegrid')


# %%
# Ucitavanje i priprema podataka
def load_data():
    """
    Ucitava podatke pripremljene u EDA fazi.
    Postavlja mesecnu frekvenciju i interpolira eventualne rupe.
    """
    df = load_modeling_data()
    
    # Postavljamo mesecnu frekvenciju (MS = month start)
    df = df.asfreq('MS')
    
    # Ako ima nedostajucih vrednosti, interpoliramo linearno
    if df.isnull().any().any():
        df = df.interpolate(method='linear')
    
    return df


def train_test_split(series, test_months=24):
    """
    Deli seriju na train i test set.
    Poslednja 24 meseca koriste se za testiranje.
    """
    train = series[:-test_months]
    test = series[-test_months:]
    return train, test


# %%
# Selekcija parametara i modelovanje
def find_best_sarima_params(train, seasonal_period=12):
    """
    Koristi pmdarima.auto_arima za automatsko pronalazenje
    optimalnih SARIMA parametara na osnovu AIC kriterijuma.
    
    Parametri pretrage:
    - p, q: 0-3 (nesezonski AR i MA redovi)
    - P, Q: 0-2 (sezonski AR i MA redovi)
    - d=1, D=1 (na osnovu EDA analize)
    """
    if not HAS_PMDARIMA:
        # Podrazumevani parametri ako pmdarima nije dostupan
        return (1, 1, 1), (1, 1, 1, 12)
    
    model = pm.auto_arima(
        train,
        start_p=0, start_q=0, max_p=3, max_q=3,
        d=1,  # obicno diferenciranje (preporuceno na osnovu EDA)
        start_P=0, start_Q=0, max_P=2, max_Q=2,
        D=1,  # sezonsko diferenciranje
        m=seasonal_period,  # sezonski period (12 meseci)
        seasonal=True,
        stepwise=True,
        suppress_warnings=True,
        error_action='ignore',
        trace=False,
        information_criterion='aic'
    )
    
    order = model.order
    seasonal_order = model.seasonal_order
    
    return order, seasonal_order


def fit_sarima(train, order, seasonal_order):
    """
    Fituje SARIMA model na train podacima.
    
    enforce_stationarity=False i enforce_invertibility=False
    omogucavaju fleksibilnije fitovanje ali zahtevaju pazljivu 
    interpretaciju rezultata.
    """
    model = SARIMAX(
        train,
        order=order,
        seasonal_order=seasonal_order,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    results = model.fit(disp=False)
    return results


# %%
# Evaluacija i prognoziranje
def ljung_box_test(residuals, lags=24):
    """
    Ljung-Box test za autokorelaciju reziduala.
    
    H0: Reziduali su nezavisni (nema autokorelacije)
    Ako je p > 0.05, zakljucujemo da model adekvatno opisuje podatke.
    """
    lb_result = acorr_ljungbox(residuals, lags=[lags], return_df=True)
    p_value = lb_result['lb_pvalue'].values[0]
    return p_value


def forecast_future(model_results, steps=12):
    """
    Generise prognozu za buduci period sa intervalima poverenja.
    Vraca prognoziranu srednju vrednost i 95% interval poverenja.
    """
    forecast = model_results.get_forecast(steps=steps)
    forecast_mean = forecast.predicted_mean
    conf_int = forecast.conf_int(alpha=0.05)
    return forecast_mean, conf_int


# %%
# Vizualizacija rezultata
def plot_forecast(train, test, predictions, forecast_mean, conf_int,
                  country, order, seasonal_order, metrics):
    """Kreira grafikon sa rezultatima modelovanja i prognozom."""
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # Gornji grafikon: Istorijski podaci + predikcije na test setu
    ax1 = axes[0]
    
    # Prikazujemo poslednje 3 godine train podataka
    train_plot = train[-36:]
    ax1.plot(train_plot.index, train_plot / 1e6, 
             color=COLORS[country], linewidth=1.2, 
             label='Train podaci', alpha=0.7)
    
    # Test podaci (stvarne vrednosti)
    ax1.plot(test.index, test / 1e6, 
             color=COLORS[country], linewidth=2, label='Stvarne vrednosti')
    
    # SARIMA predikcije na test setu
    ax1.plot(predictions.index, predictions / 1e6, 
             color='black', linestyle='--', linewidth=2, 
             label='SARIMA predikcije')
    
    # Oznaka pocetka test perioda
    ax1.axvline(x=test.index[0], color='gray', linestyle=':', alpha=0.5)
    ax1.text(test.index[0], ax1.get_ylim()[1]*0.95, ' Test period', 
             fontsize=9, va='top')
    
    ax1.set_ylabel('Nocenja (milioni)')
    ax1.set_title(f'{country} - SARIMA{order}x{seasonal_order} | MAPE: {metrics["MAPE"]:.2f}%', 
                  fontsize=12, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Donji grafikon: Prognoza za buducnost
    ax2 = axes[1]
    
    # Poslednje 2 godine istorijskih podataka
    recent = pd.concat([train[-12:], test])
    ax2.plot(recent.index, recent / 1e6, 
             color=COLORS[country], linewidth=1.5, label='Istorijski podaci')
    
    # Prognoza sa intervalom poverenja
    ax2.plot(forecast_mean.index, forecast_mean / 1e6, 
             color='darkred', linewidth=2, marker='o', markersize=4, 
             label='Prognoza (12 meseci)')
    
    ax2.fill_between(conf_int.index, 
                     conf_int.iloc[:, 0] / 1e6, 
                     conf_int.iloc[:, 1] / 1e6,
                     color='red', alpha=0.2, label='95% interval poverenja')
    
    ax2.axvline(x=forecast_mean.index[0], color='gray', linestyle=':', alpha=0.5)
    ax2.text(forecast_mean.index[0], ax2.get_ylim()[1]*0.95, ' Prognoza', 
             fontsize=9, va='top')
    
    ax2.set_xlabel('Datum')
    ax2.set_ylabel('Nocenja (milioni)')
    ax2.set_title(f'{country} - 12-mesecna prognoza', fontsize=12, fontweight='bold')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'05_sarima_forecast_{country.lower()}.png', 
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


def plot_residual_diagnostics(residuals, country):
    """
    Kreira 2x2 grafikon sa dijagnostikom reziduala:
    - Reziduali kroz vreme
    - Q-Q plot
    - ACF reziduala
    - Histogram sa KDE
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    # Reziduali kroz vreme
    axes[0, 0].plot(residuals.index, residuals / 1e6, color=COLORS[country], linewidth=0.7)
    axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
    axes[0, 0].set_title('Reziduali kroz vreme', fontweight='bold')
    axes[0, 0].set_ylabel('Reziduali (M)')
    axes[0, 0].grid(True, alpha=0.3)

    # Q-Q plot
    probplot(residuals, dist="norm", plot=axes[0, 1])
    axes[0, 1].set_title('Q-Q plot (normalnost)', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # ACF reziduala
    plot_acf(residuals, ax=axes[1, 0], lags=36, alpha=0.05)
    axes[1, 0].set_title('ACF reziduala', fontweight='bold')

    # Histogram sa KDE
    axes[1, 1].hist(residuals / 1e6, bins=25, density=True, color=COLORS[country],
                    alpha=0.7, edgecolor='white')
    # Normalnu krivu dodajemo za poredjenje
    x = np.linspace(residuals.min() / 1e6, residuals.max() / 1e6, 100)
    axes[1, 1].plot(x, norm.pdf(x, residuals.mean() / 1e6, residuals.std() / 1e6),
                    color='red', linewidth=2, label='Normalna raspodela')
    axes[1, 1].set_title('Distribucija reziduala', fontweight='bold')
    axes[1, 1].set_xlabel('Reziduali (M)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle(f'{country} - Dijagnostika reziduala SARIMA modela',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'05b_sarima_residuals_{country.lower()}.png',
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()


# %%
# Glavna analiza
def run_sarima_analysis():
    """
    Glavna funkcija koja pokrece SARIMA analizu za sve tri zemlje.
    
    Za svaku zemlju:
    1. Pronalazi optimalne parametre
    2. Fituje model na train podacima
    3. Evaluira na test setu (24 meseca)
    4. Generise 12-mesecnu prognozu
    5. Cuva rezultate i grafike
    """
    print("SARIMA MODELOVANJE I PROGNOZIRANJE")
    
    # Ucitavanje podataka
    df = load_data()
    print(f"\nUcitano {len(df)} opservacija za period " + 
          f"{df.index.min().strftime('%Y-%m')} - {df.index.max().strftime('%Y-%m')}")
    
    results_summary = []
    all_forecasts = {}
    
    for country in COUNTRY_ORDER:
        print(f"\n{'='*50}")
        print(f"{country.upper()}")
        print(f"{'='*50}")
        
        series = df[country].dropna()
        
        # Podela na train/test (poslednja 24 meseca za test)
        train, test = train_test_split(series, test_months=24)
        print(f"\nTrain: {train.index.min().strftime('%Y-%m')} - " + 
              f"{train.index.max().strftime('%Y-%m')} ({len(train)} meseci)")
        print(f"Test: {test.index.min().strftime('%Y-%m')} - " + 
              f"{test.index.max().strftime('%Y-%m')} ({len(test)} meseci)")
        
        # Pronalazenje optimalnih parametara
        print("\nTrazenje optimalnih SARIMA parametara...")
        order, seasonal_order = find_best_sarima_params(train)
        print(f"   Odabrani model: SARIMA{order}x{seasonal_order}")
        
        # Fitovanje modela
        print("\nFitovanje modela...")
        model_results = fit_sarima(train, order, seasonal_order)
        print(f"   AIC: {model_results.aic:.2f}")
        print(f"   BIC: {model_results.bic:.2f}")
        
        # Dijagnostika reziduala
        residuals = model_results.resid
        lb_pvalue = ljung_box_test(residuals)
        jb_stat, jb_pvalue = jarque_bera(residuals)
        print(f"\nDijagnostika reziduala:")
        print(f"   Ljung-Box test (lag=24): p = {lb_pvalue:.4f}", end="")
        if lb_pvalue > 0.05:
            print(" (nema znacajne autokorelacije)")
        else:
            print(" (moguca preostala autokorelacija)")
        print(f"   Jarque-Bera test: p = {jb_pvalue:.4f}", end="")
        if jb_pvalue > 0.05:
            print(" (reziduali su normalno raspodeljeni)")
        else:
            print(" (reziduali nisu normalno raspodeljeni)")

        # Grafik dijagnostike reziduala
        plot_residual_diagnostics(residuals, country)
        print(f"   Grafik sacuvan: 05b_sarima_residuals_{country.lower()}.png")

        # Predikcije na test setu
        predictions = model_results.get_prediction(
            start=test.index[0],
            end=test.index[-1]
        ).predicted_mean

        # Cuvanje test predikcija (za Diebold-Mariano test)
        test_preds_df = pd.DataFrame({
            'date': test.index,
            'actual': test.values,
            'predicted': predictions.values
        })
        test_preds_df.to_csv(DATA_DIR / f'sarima_test_predictions_{country.lower()}.csv', index=False)

        # Metrike evaluacije
        metrics = evaluate_model(test, predictions)
        print(f"\nMetrike na test setu:")
        print(f"   MAE: {metrics['MAE']/1e6:.2f}M nocenja")
        print(f"   RMSE: {metrics['RMSE']/1e6:.2f}M nocenja")
        print(f"   MAPE: {metrics['MAPE']:.2f}%")
        
        # za finalnu prognozu koristimo sve podatke (train+test)
        print("\nRefitovanje na celom datasetu za finalnu prognozu...")
        final_model = fit_sarima(series, order, seasonal_order)
        
        # 12-mesecna prognoza
        forecast_mean, conf_int = forecast_future(final_model, steps=12)
        
        print(f"\nPROGNOZA ZA NAREDNIH 12 MESECI:")
        for i, (date, value) in enumerate(forecast_mean.items()):
            lower = conf_int.iloc[i, 0]
            upper = conf_int.iloc[i, 1]
            print(f"   {date.strftime('%b %Y')}: {value/1e6:.1f}M " + 
                  f"({lower/1e6:.1f}M - {upper/1e6:.1f}M)")
        
        # Vizualizacija
        plot_forecast(train, test, predictions, forecast_mean, conf_int, 
                      country, order, seasonal_order, metrics)
        print(f"\nGrafik sacuvan: 05_sarima_forecast_{country.lower()}.png")
        
        # Cuvanje rezultata
        results_summary.append({
            'Country': country,
            'Order': str(order),
            'Seasonal_Order': str(seasonal_order),
            'AIC': model_results.aic,
            'BIC': model_results.bic,
            'MAE_millions': metrics['MAE'] / 1e6,
            'RMSE_millions': metrics['RMSE'] / 1e6,
            'MAPE': metrics['MAPE'],
            'LjungBox_pvalue': lb_pvalue
        })
        
        all_forecasts[country] = {
            'forecast': forecast_mean,
            'conf_int': conf_int
        }
    
    # Sazetak rezultata
    print("SAZETAK REZULTATA")
    
    results_df = pd.DataFrame(results_summary)
    results_df.to_csv(DATA_DIR / 'sarima_results_summary.csv', index=False)
    print("\nPoredjenje modela:")
    print(results_df.to_string(index=False))
    
    # Najbolji model po MAPE
    best_idx = results_df['MAPE'].idxmin()
    best_country = results_df.loc[best_idx, 'Country']
    best_mape = results_df.loc[best_idx, 'MAPE']
    print(f"\nNajbolja prognoza: {best_country} (MAPE = {best_mape:.2f}%)")
    
    # Cuvanje svih prognoza (sa intervalima poverenja)
    forecasts_dict = {}
    for country in COUNTRY_ORDER:
        forecasts_dict[f"{country}_forecast"] = all_forecasts[country]['forecast']
        forecasts_dict[f"{country}_lower"] = all_forecasts[country]['conf_int'].iloc[:, 0]
        forecasts_dict[f"{country}_upper"] = all_forecasts[country]['conf_int'].iloc[:, 1]
    forecasts_df = pd.DataFrame(forecasts_dict)
    forecasts_df.to_csv(DATA_DIR / 'sarima_forecasts_12months.csv')
    
    print(f"\nRezultati sacuvani:")
    print(f"   - sarima_results_summary.csv")
    print(f"   - sarima_forecasts_12months.csv")
    
    print("SARIMA ANALIZA ZAVRSENA!")
    
    return results_df, all_forecasts


if __name__ == '__main__':
    results, forecasts = run_sarima_analysis()

# %%
