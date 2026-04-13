"""
Eksploratorana analiza podataka (EDA) - Turisticka nocenja

Ovaj skript vrsi EDA analizu mesecnih podataka o turistickim nocenjima
za Italiju, Spaniju i Grcku. Ukljucuje testove stacionarnosti,
sezonsku dekompoziciju i analizu uticaja COVID-19.
"""
#%%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import warnings

# iskljucujemo upozorenja koja nepotrebno zagusuju output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='statsmodels')
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', message='The test statistic is outside')

# Statisticke biblioteke za analizu vremenskih serija
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from utils import PROJECT_ROOT, DATA_DIR, FIGURES_DIR, COLORS, COUNTRY_ORDER

# Nazivi meseci na srpskom za grafike
MONTHS_SR = ['Jan', 'Feb', 'Mar', 'Apr', 'Maj', 'Jun', 
             'Jul', 'Avg', 'Sep', 'Okt', 'Nov', 'Dec']

# Podesavanja za matplotlib
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (14, 6)
plt.rcParams['font.size'] = 11

#%%
def load_data():
    """
    Ucitava i priprema podatke o turistickim nocenjima.
    Filtrira period od 2000. godine i dodaje vremenska obelezja.
    """
    df = pd.read_csv(DATA_DIR / 'tourism_nights_monthly.csv', 
                     index_col='date', parse_dates=True)
    
    # podaci pre 2000. su nepotpuni za Grcku, zato filtriramo
    df_clean = df[df.index >= '2000-01-01'].copy()
    df_clean = df_clean.dropna()
    
    # Dodajemo pomocne kolone za analizu
    df_clean['year'] = df_clean.index.year
    df_clean['month'] = df_clean.index.month
    
    return df_clean


def print_summary(df):
    """Stampa osnovni pregled podataka."""
    print("PREGLED PODATAKA O TURISTICKIM NOCENJIMA")
    
    period_start = df.index.min().strftime('%B %Y')
    period_end = df.index.max().strftime('%B %Y')
    print(f"\nPeriod: {period_start} - {period_end}")
    print(f"Broj opservacija: {len(df)}")
    
    print("\nDESKRIPTIVNA STATISTIKA (u milionima nocenja):")
    for country in COUNTRY_ORDER:
        data = df[country] / 1e6
        print(f"\n  {country}:")
        print(f"    Prosek: {data.mean():.1f}M | St.dev: {data.std():.1f}M")
        print(f"    Min: {data.min():.1f}M | Max: {data.max():.1f}M")


def stationarity_tests(series, name):
    """
    Izvrsava ADF i KPSS testove stacionarnosti.
    
    ADF test - H0: serija ima jedinicni koren (nije stacionarna)
    KPSS test - H0: serija je stacionarna
    
    Serija je stacionarna ako: ADF p < 0.05 i KPSS p >= 0.05
    """
    series_clean = series.dropna()
    
    # Augmented Dickey-Fuller test
    adf_result = adfuller(series_clean, autolag='AIC')
    adf_stationary = adf_result[1] < 0.05
    
    # KPSS test
    kpss_result = kpss(series_clean, regression='c', nlags='auto')
    kpss_stationary = kpss_result[1] >= 0.05
    
    # Konacna ocena stacionarnosti
    is_stationary = adf_stationary and kpss_stationary
    status = "STACIONARNA" if is_stationary else "NIJE stacionarna"
    
    print(f"  {name}:")
    print(f"    ADF p={adf_result[1]:.4f} | KPSS p={kpss_result[1]:.4f} -> {status}")
    
    return {
        'adf_pvalue': adf_result[1], 
        'kpss_pvalue': kpss_result[1], 
        'is_stationary': is_stationary
    }

#%%
def plot_timeseries_overview(df):
    """Kreira grafikon sa pregledom vremenskih serija za sve tri zemlje."""
    fig, axes = plt.subplots(3, 1, figsize=(15, 11), sharex=True)
    
    for idx, country in enumerate(COUNTRY_ORDER):
        ax = axes[idx]
        data = df[country] / 1e6
        
        # Linijski grafikon sa ispunom
        ax.plot(df.index, data, color=COLORS[country], linewidth=0.9, alpha=0.9)
        ax.fill_between(df.index, data, alpha=0.15, color=COLORS[country])
        
        # Oznacavamo COVID-19 period (mart 2020 - jun 2021)
        ax.axvspan(pd.Timestamp('2020-03-01'), pd.Timestamp('2021-06-01'), 
                   alpha=0.2, color='red', label='COVID-19')
        
        ax.set_ylabel('Nocenja (milioni)')
        ax.set_title(f'{country}', fontsize=12, fontweight='bold', 
                     loc='left', color=COLORS[country])
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim(bottom=0)
        ax.legend(loc='upper left', fontsize=9)
    
    # Formatiranje x-ose
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    axes[-1].set_xlabel('Godina')
    
    fig.suptitle('Mesecna turisticka nocenja u mediteranskim zemljama', 
                 fontsize=14, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '01_timeseries_overview.png', 
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Sacuvano: 01_timeseries_overview.png")


def plot_seasonal_profile(df):
    """Kreira grafikon sa sezonskim profilom za svaku zemlju."""
    # Iskljucujemo COVID period da ne utice na proseke
    df_no_covid = df[(df.index < '2020-03-01') | (df.index > '2021-12-01')]
    monthly_avg = df_no_covid.groupby('month')[COUNTRY_ORDER].mean() / 1e6
    
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    for idx, country in enumerate(COUNTRY_ORDER):
        ax = axes[idx]
        values = monthly_avg[country].values
        
        bars = ax.bar(MONTHS_SR, values, color=COLORS[country], 
                      alpha=0.8, edgecolor='white')
        
        # Isticemo letnje mesece (jun, jul, avgust)
        for i, bar in enumerate(bars):
            if i in [5, 6, 7]:  # Jun, Jul, Avg
                bar.set_alpha(1.0)
                bar.set_edgecolor('black')
                bar.set_linewidth(1.5)
        
        ax.set_title(f'{country}', fontsize=12, fontweight='bold', 
                     color=COLORS[country])
        ax.set_xlabel('Mesec')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(axis='y', alpha=0.3)
        
        # Racunamo procenat letnjih nocenja (jun-avg)
        summer_pct = values[5:8].sum() / values.sum() * 100
        ax.text(0.95, 0.95, f'Leto: {summer_pct:.0f}%', 
                transform=ax.transAxes, fontsize=10, va='top', ha='right', 
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    axes[0].set_ylabel('Prosecna nocenja (milioni)')
    
    fig.suptitle('Sezonski profil turistickih nocenja', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '02_seasonal_profile.png', 
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Sacuvano: 02_seasonal_profile.png")

#%%
def plot_decomposition(df, country):
    """
    Dekompozicija vremenske serije na komponente:
    - Trend
    - Sezonalnost  
    - Reziduali
    
    Koristi se multiplikativni model jer sezonalnost raste sa trendom.
    """
    series = df[country].dropna()
    
    # Ako ima nultih vrednosti, koristimo aditivni model
    if (series <= 0).any():
        model = 'additive'
        series = series.replace(0, series[series > 0].min())
    else:
        model = 'multiplicative'
    
    decomposition = seasonal_decompose(series, model=model, period=12)
    
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    
    # Referentna linija zavisi od modela
    ref_line = 1 if model == 'multiplicative' else 0
    
    # Originalna serija
    axes[0].plot(series.index, series / 1e6, color=COLORS[country], linewidth=0.8)
    axes[0].set_ylabel('Original (M)')
    axes[0].set_title(f'{country} - Dekompozicija vremenske serije ({model})', 
                      fontsize=12, fontweight='bold')
    
    # Trend komponenta
    axes[1].plot(decomposition.trend.index, decomposition.trend / 1e6, 
                 color='darkblue', linewidth=1.2)
    axes[1].set_ylabel('Trend (M)')
    
    # Sezonska komponenta
    axes[2].plot(decomposition.seasonal.index, decomposition.seasonal, 
                 color='green', linewidth=0.8)
    axes[2].set_ylabel('Sezonalnost')
    axes[2].axhline(y=ref_line, color='gray', linestyle='--', alpha=0.5)
    
    # Reziduali
    axes[3].plot(decomposition.resid.index, decomposition.resid, 
                 color='red', linewidth=0.6, alpha=0.7)
    axes[3].set_ylabel('Reziduali')
    axes[3].axhline(y=ref_line, color='gray', linestyle='--', alpha=0.5)
    axes[3].set_xlabel('Datum')
    
    for ax in axes:
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'03_decomposition_{country.lower()}.png', 
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Sacuvano: 03_decomposition_{country.lower()}.png")


def plot_acf_pacf(df, country):
    """
    Kreira ACF i PACF grafike za diferenciranu seriju.
    
    Diferenciramo d=1 (obicno) i D=1 (sezonsko, lag=12) da postignemo 
    stacionarnost. Ovo je standardna priprema za SARIMA modelovanje.
    """
    # Primenjujemo dvostruko diferenciranje
    diff_series = df[country].diff(12).diff().dropna()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    
    # ACF - autokorelaciona funkcija
    plot_acf(diff_series, ax=axes[0], lags=48, alpha=0.05)
    axes[0].set_title(f'ACF - {country} (nakon diferenciranja)')
    
    # PACF - parcijalna autokorelaciona funkcija
    plot_pacf(diff_series, ax=axes[1], lags=48, alpha=0.05, method='ywm')
    axes[1].set_title(f'PACF - {country} (nakon diferenciranja)')
    
    # Oznacavamo sezonske lagove (12, 24, 36, 48)
    for ax in axes:
        for lag in [12, 24, 36, 48]:
            ax.axvline(x=lag, color='red', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f'04_acf_pacf_{country.lower()}.png', 
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Sacuvano: 04_acf_pacf_{country.lower()}.png")

#%%
def analyze_covid_impact(df):
    """
    Analizira uticaj COVID-19 pandemije na turisticka nocenja.
    Poredi proseke pre, tokom i posle pandemije.
    """
    # Definisemo periode
    pre_covid = df[df.index < '2020-03-01']
    covid_period = df[(df.index >= '2020-03-01') & (df.index < '2022-01-01')]
    post_covid = df[df.index >= '2022-01-01']
    
    print("ANALIZA UTICAJA COVID-19 NA TURISTICKA NOCENJA")
    
    for country in COUNTRY_ORDER:
        pre_avg = pre_covid[country].mean() / 1e6
        covid_avg = covid_period[country].mean() / 1e6
        post_avg = post_covid[country].mean() / 1e6
        
        # Procentualna promena
        covid_drop = (covid_avg - pre_avg) / pre_avg * 100
        recovery = (post_avg - pre_avg) / pre_avg * 100
        
        print(f"\n{country}:")
        print(f"   Pre COVID-a (2000-2020): {pre_avg:.1f}M nocenja/mesec")
        print(f"   Tokom COVID-a (2020-2021): {covid_avg:.1f}M ({covid_drop:+.1f}%)")
        print(f"   Posle COVID-a (2022+): {post_avg:.1f}M ({recovery:+.1f}% vs pre)")


def plot_correlation_heatmap(df):
    """Kreira heatmapu korelacije izmedju zemalja."""
    corr = df[COUNTRY_ORDER].corr()

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt='.3f', cmap='RdYlGn', vmin=0.5, vmax=1,
                square=True, linewidths=1, ax=ax,
                xticklabels=COUNTRY_ORDER, yticklabels=COUNTRY_ORDER)
    ax.set_title('Korelacija mesecnih turistickih nocenja', fontsize=13, fontweight='bold')

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '02b_correlation_heatmap.png',
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Sacuvano: 02b_correlation_heatmap.png")


def plot_covid_recovery(df):
    """
    Analiza brzine oporavka od COVID-19 pandemije.
    Prikazuje mesecne vrednosti i pronalazi tacku oporavka.
    """
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

    recovery_dates = {}

    for idx, country in enumerate(COUNTRY_ORDER):
        ax = axes[idx]
        series = df[country] / 1e6

        # Pre-COVID prosek (mesecni)
        pre_covid = df[df.index < '2020-03-01'][country]
        pre_covid_monthly_avg = pre_covid.groupby(pre_covid.index.month).mean() / 1e6

        # Period za prikaz: 2019-2024
        mask = (df.index >= '2019-01-01') & (df.index <= '2024-12-01')
        plot_data = series[mask]

        ax.plot(plot_data.index, plot_data, color=COLORS[country], linewidth=1.5, label=country)

        # Referentna linija - pre-COVID proseci po mesecu
        ref_values = [pre_covid_monthly_avg[d.month] for d in plot_data.index]
        ax.plot(plot_data.index, ref_values, color='gray', linestyle='--',
                linewidth=1, alpha=0.7, label='Pre-COVID prosek')

        # COVID zona
        ax.axvspan(pd.Timestamp('2020-03-01'), pd.Timestamp('2021-06-01'),
                   alpha=0.15, color='red')

        # Pronalazimo mesec oporavka (12m rolling >= 90% pre-COVID rolling)
        rolling_12m = df[country].rolling(12).mean()
        pre_covid_rolling = pre_covid.mean()
        threshold = pre_covid_rolling * 0.9

        post_covid_rolling = rolling_12m[rolling_12m.index >= '2021-07-01']
        recovered = post_covid_rolling[post_covid_rolling >= threshold]
        if len(recovered) > 0:
            recovery_date = recovered.index[0]
            recovery_dates[country] = recovery_date
            ax.axvline(x=recovery_date, color=COLORS[country], linestyle=':', alpha=0.7)
            ax.text(recovery_date, ax.get_ylim()[0], f' Oporavak\n {recovery_date.strftime("%b %Y")}',
                    fontsize=8, va='bottom', color=COLORS[country])

        ax.set_ylabel('Nocenja (M)')
        ax.set_title(f'{country}', fontsize=11, fontweight='bold', loc='left', color=COLORS[country])
        ax.legend(loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Oporavak turistickih nocenja posle COVID-19', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / '01b_covid_recovery.png',
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Sacuvano: 01b_covid_recovery.png")

    # Ispis rezultata
    print("\nBRZINA OPORAVKA (90% pre-COVID nivoa, 12m rolling):")
    for country in COUNTRY_ORDER:
        if country in recovery_dates:
            print(f"   {country}: {recovery_dates[country].strftime('%B %Y')}")

    if recovery_dates:
        fastest = min(recovery_dates, key=recovery_dates.get)
        print(f"\n   Najbrzi oporavak: {fastest}")


def run_full_eda():
    """
    Pokrece kompletnu EDA analizu.
    Ovo je glavna funkcija koja koordinira sve korake analize.
    """
    print("EKSPLORATORANA ANALIZA PODATAKA - TURISTICKA NOCENJA")
    
    # Korak 1: Ucitavanje podataka
    print("\nUcitavanje podataka...")
    df = load_data()
    print_summary(df)
    
    # Korak 2: Testovi stacionarnosti
    print("TESTOVI STACIONARNOSTI")
    
    print("\nOriginalne serije:")
    for country in COUNTRY_ORDER:
        stationarity_tests(df[country], country)
    
    print("\nPosle diferenciranja (d=1, D=1):")
    for country in COUNTRY_ORDER:
        diff_series = df[country].diff(12).diff().dropna()
        stationarity_tests(diff_series, country)
    
    # Korak 3: Analiza uticaja COVID-a
    analyze_covid_impact(df)
    
    # Korak 4: Kreiranje grafika
    print("KREIRANJE VIZUALIZACIJA")
    
    plot_timeseries_overview(df)
    plot_seasonal_profile(df)
    plot_correlation_heatmap(df)
    plot_covid_recovery(df)

    for country in COUNTRY_ORDER:
        plot_decomposition(df, country)
        plot_acf_pacf(df, country)
    
    # Korak 5: Sacuvaj podatke za modelovanje
    df_modeling = df[COUNTRY_ORDER].copy()
    df_modeling.to_csv(DATA_DIR / 'tourism_nights_for_modeling.csv')
    print(f"\nPodaci za modelovanje sacuvani: tourism_nights_for_modeling.csv")
    
    print("EDA ZAVRSENA!")
    print(f"\nSvi grafici sacuvani u: {FIGURES_DIR}")
    
    return df


if __name__ == '__main__':
    df = run_full_eda()

# %%
