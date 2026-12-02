import os
import re
import json
import time
import base64
import pandas as pd
from google import genai
from google.genai import types
from anthropic import AnthropicVertex

# ── Configurações e Chaves ──────────────────────────────────────────────────
CHAVES = [
    c for c in [
        os.environ.get("GEMINI_API_KEY_1"),
        os.environ.get("GEMINI_API_KEY_2"),
        os.environ.get("GEMINI_API_KEY_3"),
        os.environ.get("GEMINI_API_KEY_4"),
    ] if c
]
NOMES = ["redacao_key", "mafra_key", "millena_key", "gui_key"][:len(CHAVES)]

MODELO      = "gemini-3.1-flash-lite"
MODELO_CL   = "claude-sonnet-5"
PROJETO_GCP = os.environ.get("GOOGLE_CLOUD_PROJECT")
NIVEIS      = [0, 40, 80, 120, 160, 200]
PAUSA       = 4
TEMPERATURA = 0.0

BASE        = './data'
PASTA       = f'{BASE}/Redacoes_Processadas'
os.makedirs(PASTA, exist_ok=True)

PARQUET_AES = f'{BASE}/previously-annotated_ensino-medio-aes_dataset.parquet'
PARQUET_HTR = f'{BASE}/previously-annotated_ensino-medio-htr_transcription.parquet'
ARQ_TEMAS   = f'{PASTA}/temas_extraidos.json'
SAIDA_AES   = f'{PASTA}/rq2_aes_bruto.csv'

with open('./prompts/rq2_scoring_enem.txt', 'r', encoding='utf-8') as f:
    RUBRICA = f.read()

with open(ARQ_TEMAS, 'r', encoding='utf-8') as f:
    temas = json.load(f)

# ── Preparação do Dataset AES (n=648) ───────────────────────────────────────
aes = pd.read_parquet(PARQUET_AES)
htr = pd.read_parquet(PARQUET_HTR)

# Recupera o mapeamento de tema por lote gerado na etapa de Topic Matching
htr_temas = pd.read_parquet(f'{PASTA}/htr_com_temas.parquet')
aes['id_num'] = aes['path'].str.extract(r'(\d+)\.jpeg')[0]
htr_temas['id_num'] = htr_temas['path'].str.extract(r'(\d+)\.jpeg')[0]

aes = aes.merge(htr_temas[['id_num', 'lote', 'tema_lote', 'tema_txt']], on='id_num', how='left')
aes = aes.merge(htr[['path', 'text']].rename(columns={'text': 'texto_transcrito'}), on='path', how='left')
aes['id'] = aes['path'].str.replace(r'^images/|\.jpeg$', '', regex=True)

# ── Funções de Inferência ───────────────────────────────────────────────────
_idx = 0
CAMPOS = ["id", "condicao", "repeticao", "c1", "c2", "c3", "c4", "c5", "total",
          "fora_da_escala", "c5_elementos", "tetos_aplicados", "justificativa"]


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
        r[k] = min(NIVEIS, key=lambda n: abs(n - v))
    r["fora_da_escala"]  = fora
    r["c5_elementos"]    = ", ".join(map(str, d.get("c5_elementos", [])))
    r["tetos_aplicados"] = ", ".join(map(str, d.get("tetos_aplicados", [])))
    r["justificativa"]   = str(d.get("justificativa", ""))[:1500]
    return r


def corrigir(texto, tema=None, neutro=False, tentativas_max=8):
    global _idx
    rub = RUBRICA.replace(
        "O texto foi transcrito fielmente, preservando os erros de escrita do original.\nAvalie os desvios como se estivessem no manuscrito.",
        "Avalie o texto dissertativo-argumentativo apresentado abaixo."
    ) if neutro else RUBRICA

    entrada = rub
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
                _idx = (_idx + 1) % len(CHAVES)
                if _idx == 0:
                    time.sleep(60)
            else:
                time.sleep(2 ** t)
    raise RuntimeError("falhou em todas as tentativas")


def corrigir_imagem(caminho_img, tema=None, tentativas_max=8):
    global _idx
    rub = RUBRICA.replace(
        "O texto foi transcrito fielmente, preservando os erros de escrita do original.\nAvalie os desvios como se estivessem no manuscrito.",
        "Leia atentamente o manuscrito na imagem anexada e avalie os desvios diretamente a partir da escrita original."
    )
    entrada = rub + (f"\n\nTEMA PROPOSTO:\n{tema}\n" if tema else "")

    with open(caminho_img, "rb") as f:
        part_img = types.Part.from_bytes(data=f.read(), mime_type="image/jpeg")

    for t in range(tentativas_max):
        try:
            cli = genai.Client(api_key=CHAVES[_idx])
            resp = cli.models.generate_content(
                model=MODELO, contents=[part_img, entrada],
                config=types.GenerateContentConfig(temperature=TEMPERATURA,
                                                   response_mime_type="application/json"))
            return _parse(resp.text)
        except Exception as e:
            err = str(e).lower()
            if any(x in err for x in ["429", "quota", "exhausted"]):
                _idx = (_idx + 1) % len(CHAVES)
                if _idx == 0:
                    time.sleep(60)
            else:
                time.sleep(2 ** t)
    raise RuntimeError("falhou em todas as tentativas")


def corrigir_claude(texto, tema=None, tentativas_max=6):
    cli = AnthropicVertex(region="global", project_id=PROJETO_GCP)
    entrada = RUBRICA + (f"\n\nTEMA PROPOSTO:\n{tema}\n" if tema else "") + f"\nREDAÇÃO:\n{texto}"

    for t in range(tentativas_max):
        try:
            msg = cli.messages.create(
                model=MODELO_CL, max_tokens=1024, temperature=TEMPERATURA,
                messages=[{"role": "user", "content": entrada}]
            )
            txt = "".join(b.text for b in msg.content if b.type == "text")
            return _parse(txt)
        except Exception as e:
            time.sleep(2 ** t)
    raise RuntimeError("falhou Claude")


def executar_condicao(df, col_texto, condicao, saida, repeticoes=1, modo="texto"):
    if not os.path.exists(saida):
        pd.DataFrame(columns=CAMPOS).to_csv(saida, index=False)
    feitos = set(map(tuple, pd.read_csv(saida)[["id", "condicao", "repeticao"]].values.tolist()))

    for rep in range(repeticoes):
        for _, row in df.iterrows():
            ident = row["id"]
            if (ident, condicao, rep) in feitos:
                continue
            try:
                if modo == "imagem":
                    caminho = os.path.join(BASE, row["path"])
                    r = corrigir_imagem(caminho, row["tema_txt"])
                elif modo == "claude":
                    r = corrigir_claude(str(row[col_texto]), row["tema_txt"])
                elif modo == "neutro":
                    r = corrigir(str(row[col_texto]), row["tema_txt"], neutro=True)
                else:
                    r = corrigir(str(row[col_texto]), row["tema_txt"])
            except Exception as e:
                print(f"FALHOU {ident} [{condicao}]: {e}")
                continue

            linha = {"id": ident, "condicao": condicao, "repeticao": rep,
                     **{k: r[k] for k in ["c1", "c2", "c3", "c4", "c5"]},
                     "total": sum(r[f"c{i}"] for i in range(1, 6)),
                     "fora_da_escala": r["fora_da_escala"], "c5_elementos": r["c5_elementos"],
                     "tetos_aplicados": r["tetos_aplicados"], "justificativa": r["justificativa"]}
            pd.DataFrame([linha])[CAMPOS].to_csv(saida, mode="a", header=False, index=False)
            time.sleep(PAUSA)


if __name__ == "__main__":
    executar_condicao(aes, "text", "aes_revisado", SAIDA_AES, repeticoes=1, modo="texto")
    executar_condicao(aes, "texto_transcrito", "aes_transcrito", SAIDA_AES, repeticoes=1, modo="texto")
    executar_condicao(aes, "texto_transcrito", "aes_transcrito_neutro", SAIDA_AES, repeticoes=1, modo="neutro")
    executar_condicao(aes, "path", "imagem_bruta", SAIDA_AES, repeticoes=3, modo="imagem")
    executar_condicao(aes, "text", "aes_revisado_claude", SAIDA_AES, repeticoes=1, modo="claude")