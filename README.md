# Primena modela vremenskih serija za analizu i predvidjanje broja turistickih nocenja

Master rad u kome se porede tri pristupa prognoziranju mesecnih turistickih nocenja u Italiji, Spaniji i Grckoj: klasican statisticki model (SARIMA), Metin Prophet i gradient boosting (XGBoost). Kao referentni benchmark koriscen je Seasonal Naive pristup.

Podaci pokrivaju period januar 2000 - oktobar 2025 (308 meseci po zemlji) i preuzeti su sa Eurostata (dataset `tour_occ_nim`).

## Rezultati

| Zemlja | Seasonal Naive | SARIMA | Prophet | XGBoost |
|--------|----------------|--------|---------|---------|
| Italija | **5.71%** | 13.19% | 9.15% | 6.48% |
| Spanija | **4.99%** | 12.73% | 9.37% | 5.58% |
| Grcka | **3.83%** | 42.42% | 52.36% | 16.95% |

MAPE na test setu od 24 meseca (nov 2023 - okt 2025). Boldovane vrednosti oznacavaju najbolji rezultat po zemlji.

XGBoost je najbolji medju modelima, ali Seasonal Naive (prognoza = isti mesec prosle godine) ga nadmasuje za sve tri zemlje. To je posledica stabilnog post-COVID perioda gde turizam raste linearno i predvidljivo, pa proslogogodisnja vrednost jako dobro pogadja.

## Pokretanje

```bash
git clone <repo-url>
cd master_rad_turizam
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# redosled je bitan
python src/tourism_eda.py
python src/tourism_sarima.py
python src/tourism_prophet.py
python src/tourism_xgboost.py
python src/tourism_advanced.py
```

Notebook `notebooks/01_tourism_data_download.ipynb` preuzima sirove podatke sa Eurostat API-ja. Ne treba ga pokretati ponovo jer CSV fajl vec postoji u `data/`.

## Struktura projekta

```
data/
  figures/                          27 grafika
  tourism_nights_monthly.csv        sirovi mesecni podaci
  tourism_nights_for_modeling.csv   ocisceni podaci (output iz EDA)
  *_results_summary.csv             metrike po modelu
  *_test_predictions_*.csv          predikcije na test setu
  *_forecasts_12months.csv          12-mesecne prognoze
  final_model_comparison.csv        poredjenje svih modela

src/
  utils.py                 deljene konstante i pomocne funkcije
  tourism_eda.py           stacionarnost, dekompozicija, COVID analiza
  tourism_sarima.py        auto_arima + SARIMAX + dijagnostika reziduala
  tourism_prophet.py       Prophet sa multiplikativnom sezonalnoscu
  tourism_xgboost.py       31 feature, early stopping, rekurzivna prognoza
  tourism_advanced.py      expanding window CV, Optuna, kvantilna regresija, DM test

notebooks/
  01_tourism_data_download.ipynb    preuzimanje podataka sa Eurostata
```

EDA mora da se pokrene prva jer kreira `tourism_nights_for_modeling.csv` koji koriste svi modeli. `tourism_advanced.py` ide poslednja jer cita rezultate sva tri modela.

## Podaci

Izvor: Eurostat, dataset `tour_occ_nim` (Nights spent at tourist accommodation establishments). Mesecni podaci za Italiju (IT), Spaniju (ES) i Grcku (EL), ukupan broj nocenja svih turista u svim tipovima smestaja. Grcka ima podatke tek od 1994, pa je period uskladjen na 2000+ gde sve tri zemlje imaju kompletne serije.

## Metodologija

SARIMA: klasican Box-Jenkins pristup, parametri se biraju automatski preko `auto_arima` (pmdarima) sa fiksiranim d=1, D=1 na osnovu ADF/KPSS testova stacionarnosti.

Prophet: Metin model koji rastavlja seriju na trend, godisnju i mesecnu sezonalnost. Koristi multiplikativni mod jer sezonske amplitude rastu proporcionalno trendu. Automatski detektuje promene trenda (ukljucujuci COVID-19 pad).

XGBoost: gradient boosting sa 31 rucno kreiranim feature-om. Tu spadaju lagovi (1, 2, 3, 6, 12 meseci), rolling statistike (prosek, std, min, max za prozore od 3, 6 i 12 meseci), sezonski indikatori (mesec, kvartal, ciklicni encoding, is_summer, is_peak), COVID markeri, vremenski trend i year-over-year promene. Prognoza buducih meseci se radi rekurzivno.

Napredna analiza dopunjuje osnovne modele sa: expanding window cross-validation (15 foldova), Optuna hyperparameter tuning (30 trial-ova), kvantilna regresija za 95% intervale poverenja i Diebold-Mariano test za statisticko poredjenje tacnosti modela.

Svi modeli koriste isti train/test split: poslednjih 24 meseca za testiranje, ostalo za treniranje. Za finalnu 12-mesecnu prognozu model se ponovo trenira na celom datasetu.

## Nalazi

Kompleksniji model ne znaci nuzno bolji model. Seasonal Naive (doslovno "isti mesec prosle godine") je pobedio sve tri modela za sve tri zemlje. Razlog je stabilan post-COVID period gde turizam raste predvidljivo iz godine u godinu, pa proslogogodisnja vrednost prirodno jako dobro pogadja.

Medju modelima, XGBoost je ubedljivo najbolji i smanjuje gresku za 51-60% u odnosu na SARIMA. Sezonski indikatori (`is_peak` i `is_summer`) nose preko 88% feature importance za Italiju, sto znaci da je model u sustini naucio da je sezona daleko najbitniji faktor.

Grcka je najtezi slucaj za prognozu. Oko 52% godisnjeg turizma je koncentrisano u tri letnja meseca, sto je ekstremna sezonalnost. SARIMA gresi 42%, Prophet 52%, XGBoost 17%, dok Naive sa 3.83% nadmasuje sve.

SARIMA i Prophet su optereceni COVID periodom u podacima za trening. Pandemijski sok im kvari procenu normalnog nivoa turizma. XGBoost ovo resava eksplicitnim `is_covid` feature-om koji modelu kaze da su ti meseci anomalija.

Diebold-Mariano test sa HAC korekcijom pokazuje da je prednost XGBoost-a nad SARIMA-om statisticki znacajna samo za Grcku (p=0.038). Za Italiju je marginalna (p=0.057), a za Spaniju nije znacajna (p=0.14).

## Kljucne reci

turizam, turisticka nocenja, vremenske serije, SARIMA, Prophet, XGBoost, masinsko ucenje, sezonalnost, Eurostat
