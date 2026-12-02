import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_error as rmse, mean_absolute_error, cohen_kappa_score
from scipy.stats import pearsonr, spearmanr

PASTA = './data/Redacoes_Processadas'
SAIDA_ESSAY = f'{PASTA}/rq2_essaybr_bruto.csv'

p = pd.read_csv(SAIDA_ESSAY)
p = p[(p["condicao"] == "essaybr") & (p["repeticao"] == 0)]
base = amostra[["id_redacao"] + COMPS_H + ["nota_humana_total"]].copy()
base.columns = ["id", "h1", "h2", "h3", "h4", "h5", "h_total"]
av = p.merge(base, on="id", how="inner")
print(f"{len(av)} redações | respostas fora da escala corrigidas: {int(av['fora_da_escala'].sum())}")

linhas = {}
for i in range(1, 6):
    y, q = av[f"h{i}"].astype(int) // 40, av[f"c{i}"].astype(int) // 40
    linhas[f"C{i}"] = {
        "MAE":       mean_absolute_error(av[f"h{i}"], av[f"c{i}"]),
        "RMSE":      rmse(av[f"h{i}"], av[f"c{i}"]),
        "QWK":       cohen_kappa_score(y, q, weights="quadratic", labels=list(range(6))),
        "exato_%":   100 * (y == q).mean(),
        "adj_%":     100 * (abs(y - q) <= 1).mean(),
        "diverg_%":  100 * ((av[f"c{i}"] - av[f"h{i}"]).abs() > 80).mean(),
        "vies":      (av[f"c{i}"] - av[f"h{i}"]).mean(),
    }
linhas["TOTAL"] = {
    "MAE":      mean_absolute_error(av["h_total"], av["total"]),
    "RMSE":     rmse(av["h_total"], av["total"]),
    "QWK":      cohen_kappa_score(av["h_total"] // 40, av["total"] // 40, weights="quadratic"),
    "exato_%":  100 * (av["h_total"] == av["total"]).mean(),
    "adj_%":    100 * ((av["h_total"] - av["total"]).abs() <= 80).mean(),
    "diverg_%": 100 * ((av["total"] - av["h_total"]).abs() > 100).mean(),
    "vies":     (av["total"] - av["h_total"]).mean(),
}
tab = pd.DataFrame(linhas).T.round(3)
tab.to_csv(f'{PASTA}/rq2_metricas_essaybr.csv')
print(tab.to_string())

r, pv = pearsonr(av["h_total"], av["total"]); rho, pv2 = spearmanr(av["h_total"], av["total"])
print(f"\nnota total   Pearson r={r:.3f} (p={pv:.1e}) | Spearman rho={rho:.3f} (p={pv2:.1e})")

# comparação com o Gemini 2.0 Flash do artigo (Tabela 4)
artigo = pd.Series({"C1": 21.18, "C2": 24.14, "C3": 26.15, "C4": 28.42, "C5": 39.76, "TOTAL": 109.94})
print("\nMAE   seu resultado vs. artigo (Mello et al., 2025):")
print(pd.DataFrame({"seu": tab["MAE"], "artigo": artigo, "delta": (tab["MAE"] - artigo).round(2)}).to_string())