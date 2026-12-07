"""
data.py — Preparação dos dados de geração solar.

Fonte real: PVGIS (Comissão Europeia, JRC) — série horária de potência de
um sistema FV de 1 kWp, estimada a partir de irradiância de satélite (SARAH2).

Cada AMOSTRA do GAN = 1 dia = vetor de 24 valores (kW por kWp instalado, 0..1).
"""
import os
import numpy as np
import pandas as pd

PELOTAS = dict(lat=-31.77, lon=-52.34)
PVGIS_URL = "https://re.jrc.ec.europa.eu/api/v5_2/seriescalc"


def download_pvgis(lat=PELOTAS["lat"], lon=PELOTAS["lon"], start=2005, end=2020,
                   cache="data/pvgis_pelotas.csv"):
    """Baixa a série horária do PVGIS (sem chave de API) e salva em CSV."""
    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["time_utc"])
    import requests
    params = dict(lat=lat, lon=lon, startyear=start, endyear=end,
                  pvcalculation=1, peakpower=1, loss=14, angle=30,
                  aspect=180,   # PVGIS: 0 = sul, 180 = norte. No hemisfério sul o painel olha para o NORTE
                  outputformat="json")
    print(f"Baixando PVGIS {start}-{end} para ({lat}, {lon})...")
    r = requests.get(PVGIS_URL, params=params, timeout=300)
    r.raise_for_status()
    hourly = r.json()["outputs"]["hourly"]
    df = pd.DataFrame(hourly)
    df["time_utc"] = pd.to_datetime(df["time"], format="%Y%m%d:%H%M")
    df = df[["time_utc", "P", "G(i)", "T2m"]]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    df.to_csv(cache, index=False)
    print(f"OK: {len(df)} horas salvas em {cache}")
    return df


def to_daily_profiles(df, utc_offset_h=-3, peak_w=1000.0):
    """Converte a série horária em matriz (n_dias, 24) no horário local."""
    d = df.copy()
    d["local"] = d["time_utc"] + pd.Timedelta(hours=utc_offset_h)
    d["date"] = d["local"].dt.date
    d["hour"] = d["local"].dt.hour
    table = d.pivot_table(index="date", columns="hour", values="P", aggfunc="mean")
    table = table.dropna()                          # só dias com 24 h completas
    X = (table.values / peak_w).clip(0, 1).astype(np.float32)
    months = np.array([pd.Timestamp(x).month for x in table.index])
    return X, months, list(table.index)


def make_test_profiles(n_days=5844, seed=0):
    """
    DADOS DE TESTE (NÃO usar nos resultados!) — só para validar o código
    sem internet. Céu claro geométrico + nuvens com PERSISTÊNCIA entre dias
    (cadeia de Markov: um dia nublado tende a ser seguido de outro), como no clima real.
    """
    rng = np.random.default_rng(seed)
    lat = np.radians(-31.77)
    P = np.array([[0.75, 0.18, 0.07],      # sol -> sol/parcial/nublado
                  [0.35, 0.45, 0.20],
                  [0.20, 0.30, 0.50]])
    X, months, years, doys, kind = [], [], [], [], 0
    for i in range(n_days):
        doy = i % 365 + 1
        decl = np.radians(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
        h = np.radians((np.arange(24) + 0.5 - 12) * 15)
        cosz = np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.cos(h)
        clear = 0.85 * np.clip(cosz, 0, None) ** 1.15
        kind = rng.choice(3, p=P[kind])
        base = [0.95, 0.6, 0.2][kind]
        noise = [0.03, 0.25, 0.08][kind]
        k = np.clip(base + noise * rng.standard_normal(24), 0.03, 1)
        X.append(clear * k)
        months.append((pd.Timestamp("2015-01-01") + pd.Timedelta(days=doy - 1)).month)
        years.append(2005 + i // 365)
        doys.append(doy)
    return np.array(X, np.float32), np.array(months), np.array(years), np.array(doys)


def load_dataset(source="pvgis", with_doy=False, **kw):
    """Retorna X (dias x 24), mês e ano de cada dia (ordem cronológica); com with_doy, também o dia do ano."""
    if source == "pvgis":
        X, months, dates = to_daily_profiles(download_pvgis(**kw))
        years = np.array([pd.Timestamp(d).year for d in dates])
        doys = np.array([pd.Timestamp(d).dayofyear for d in dates])
    else:
        X, months, years, doys = make_test_profiles()
    return (X, months, years, doys) if with_doy else (X, months, years)


def doy_to_month(doy):
    return np.array([(pd.Timestamp("2015-01-01") + pd.Timedelta(days=int(d) - 1)).month for d in np.atleast_1d(doy)])


TEST_YEARS = (2018, 2019, 2020)


def split_by_year(X, years, test_years=TEST_YEARS, extra=None):
    """
    Divisão SEM VAZAMENTO: anos inteiros de teste que o modelo nunca viu.
    Dias vizinhos são parecidos (frentes frias duram vários dias); numa divisão
    aleatória por dia, quase todo dia de teste tem um "irmão" no treino.
    """
    test = np.isin(years, test_years)
    if extra is not None:
        return X[~test], X[test], extra[~test], extra[test]
    return X[~test], X[test]


def split_random(X, test_frac=0.2, seed=42):
    """Divisão aleatória por dia (versão antiga) — mantida só para medir o vazamento."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(len(X) * test_frac)
    return X[idx[n_test:]], X[idx[:n_test]]
