import os
import re
import json
import time
import pandas as pd
from google import genai
from google.genai import types

# ── chaves ──────────────────────────────────────────────────────────
chave_redacao = os.environ.get("GEMINI_API_KEY_1")
chave_mafra   = os.environ.get("GEMINI_API_KEY_2")
chave_millena = os.environ.get("GEMINI_API_KEY_3")
chave_gui     = os.environ.get("GEMINI_API_KEY_4")

CHAVES = [c for c in [chave_redacao, chave_mafra, chave_millena, chave_gui] if c]
NOMES  = ["redacao_key", "mafra_key", "millena_key", "gui_key"][:len(CHAVES)]
print(f"{len(CHAVES)} chaves | principal: {NOMES[0] if NOMES else 'nenhuma'}")

MODELO      = "gemini-3.1-flash-lite"
NIVEIS      = [0, 40, 80, 120, 160, 200]
REPETICOES  = 1
PAUSA       = 4
TEMPERATURA = 0.0

BASE          = './data'
PASTA         = f'{BASE}/Redacoes_Processadas'; os.makedirs(PASTA, exist_ok=True)
CSV_ESSAY     = f'{BASE}/TranscriptionLLM/extended_essay-br.csv'
CSV_PROMPTS   = f'{BASE}/TranscriptionLLM/prompts.csv'
SAIDA_ESSAY   = f'{PASTA}/rq2_essaybr_bruto.csv'
FRAC_AMOSTRA  = 0.15
SEED          = 42

# Carrega a rubrica a partir da pasta prompts/
with open('./prompts/rq2_scoring_enem.txt', 'r', encoding='utf-8') as f:
    RUBRICA = f.read()

_idx = 0


def _parse(txt):
    m = re.search(r"\{.*\}", txt, re.S)
    if not m:
        raise ValueError(f"sem JSON: {txt[:200]}")
    d = json.loads(m.group(0))
    r, fora = {}, False
    for k in ["c1", "c2", "c3", "c4", "c5"]:
        v = int(round(float(d[k])))
        if v not in NIVEIS:
            fora = True
        r[k] = min(NIVEIS, key=lambda n: abs(n - v))     # ancora no nível válido mais próximo
    r["fora_da_escala"]  = fora
    r["c5_elementos"]    = ", ".join(map(str, d.get("c5_elementos", [])))
    r["tetos_aplicados"] = ", ".join(map(str, d.get("tetos_aplicados", [])))
    r["justificativa"]   = str(d.get("justificativa", ""))[:1500]
    return r


def corrigir(texto, tema=None, tentativas_max=8):
    global _idx
    entrada = RUBRICA
    entrada += (f"\n\nTEMA PROPOSTO:\n{tema}\n" if tema else
                "\n\n(Tema não fornecido. Infira o assunto pelo próprio texto e não penalize fuga ao tema.)\n")
    entrada += f"\nREDAÇÃO:\n{texto}"

    for t in range(tentativas_max):
        try:
            cli = genai.Client(api_key=CHAVES[_idx])
            resp = cli.models.generate_content(
                model=MODELO, contents=entrada,
                config=types.GenerateContentConfig(temperature=TEMPERATURA,
                                                   response_mime_type="application/json"))
            return _parse(resp.text)

        except Exception as e:
            err = str(e).lower()
            if any(x in err for x in ["429", "quota", "exhausted"]):
                # só troca de chave quando é limite de fato
                _idx = (_idx + 1) % len(CHAVES)
                print(f"   cota estourada -> {NOMES[_idx]}")
                if _idx == 0:
                    print("   todas no limite, aguardando 60s...")
                    time.sleep(60)
            else:
                # erro transitório: repete na MESMA chave, com espera crescente
                print(f"   erro ({NOMES[_idx]}): {str(e)[:110]}")
                time.sleep(2 ** t)
    raise RuntimeError("falhou em todas as tentativas")


CAMPOS = ["id", "condicao", "repeticao", "c1", "c2", "c3", "c4", "c5", "total",
          "fora_da_escala", "c5_elementos", "tetos_aplicados", "justificativa"]


def corrigir_lote(df, col_id, col_texto, condicao, saida, repeticoes=REPETICOES, col_tema=None):
    if not os.path.exists(saida):
        pd.DataFrame(columns=CAMPOS).to_csv(saida, index=False)
    feitos = set(map(tuple, pd.read_csv(saida)[["id", "condicao", "repeticao"]].values.tolist()))
    if feitos:
        print(f"{len(feitos)} correções já registradas — serão puladas")

    total, n = len(df) * repeticoes, 0
    for rep in range(repeticoes):
        for _, row in df.iterrows():
            n += 1
            ident = row[col_id]
            if (ident, condicao, rep) in feitos:
                continue
            texto = str(row[col_texto])
            if len(texto.strip()) < 50:
                print(f"[{n}/{total}] texto curto demais, pulando {ident}")
                continue
            try:
                r = corrigir(texto, row[col_tema] if col_tema else None)
            except Exception as e:
                print(f"[{n}/{total}] FALHOU {ident}: {e}")
                continue
            linha = {"id": ident, "condicao": condicao, "repeticao": rep,
                     **{k: r[k] for k in ["c1", "c2", "c3", "c4", "c5"]},
                     "total": sum(r[f"c{i}"] for i in range(1, 6)),
                     "fora_da_escala": r["fora_da_escala"], "c5_elementos": r["c5_elementos"],
                     "tetos_aplicados": r["tetos_aplicados"], "justificativa": r["justificativa"]}
            pd.DataFrame([linha])[CAMPOS].to_csv(saida, mode="a", header=False, index=False)
            if n % 10 == 0 or n <= 3:
                print(f"[{n}/{total}] rep{rep} {ident} -> {linha['total']}")
            time.sleep(PAUSA)
    print("concluído:", saida)