import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import mean_absolute_error, root_mean_squared_error as rmse, cohen_kappa_score
import scikit_posthocs as sp

PASTA     = './Redacoes_Processadas'
SAIDA_AES = f'{PASTA}/rq2_aes_bruto.csv'

df_raw = pd.read_csv(SAIDA_AES)
df_rep0 = df_raw[df_raw["repeticao"] == 0].copy()

# Pivota os totais por condição experimental
piv = df_rep0.pivot(index="id", columns="condicao", values="total").dropna()
condicoes = list(piv.columns)
print(f"Amostra pareada completa: n = {len(piv)} | Condições: {condicoes}")

# Wilcoxon pareado com correção de Bonferroni + Tamanho de efeito r
n_pares = len(condicoes) * (len(condicoes) - 1) // 2
resultados_wilcoxon = []

for i in range(len(condicoes)):
    for j in range(i + 1, len(condicoes)):
        c1, c2 = condicoes[i], condicoes[j]
        diff = piv[c1] - piv[c2]
        stat_w, p_w = wilcoxon(piv[c1], piv[c2])
        p_bonf = min(1.0, p_w * n_pares)

        # Aproximação normal Z para tamanho de efeito r = |Z| / sqrt(N)
        n_nz = np.sum(diff != 0)
        mean_w = n_nz * (n_nz + 1) / 4.0
        std_w = np.sqrt(n_nz * (n_nz + 1) * (2 * n_nz + 1) / 24.0)
        z = (stat_w - mean_w) / std_w if std_w > 0 else 0.0
        r_effect = abs(z) / np.sqrt(len(piv))

        resultados_wilcoxon.append({
            "par": f"{c1} vs {c2}",
            "W": stat_w,
            "p_raw": p_w,
            "p_bonferroni": p_bonf,
            "r_effect": round(r_effect, 3),
            "diff_mediana": np.median(diff)
        })

df_wilcoxon = pd.DataFrame(resultados_wilcoxon)
df_wilcoxon.to_csv(f'{PASTA}/rq2_testes_wilcoxon.csv', index=False)
print("\nTestes Pareados de Wilcoxon (Bonferroni):")
print(df_wilcoxon.to_string(index=False))