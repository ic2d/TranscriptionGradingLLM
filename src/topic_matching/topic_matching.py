import re
import json
import unicodedata
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PARQUET_HTR = './data/previously-annotated_ensino-medio-htr_transcription.parquet'
ARQ_TEMAS   = './data/Redacoes_Processadas/temas_extraidos.json'

with open(ARQ_TEMAS, 'r', encoding='utf-8') as f:
    temas = json.load(f)


def norm(s):
    s = unicodedata.normalize('NFKD', str(s)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'\s+', ' ', s)


htr = pd.read_parquet(PARQUET_HTR)
htr['lote'] = htr['path'].str.extract(r'Lote=(\d+)')[0].astype(int)
print(f"{len(htr)} redações transcritas | lotes {htr['lote'].min()}–{htr['lote'].max()}")

# ── frases oficiais, transcritas das propostas ────────────────────────────
# extração automática falhava: o regex pegava "sobre o tema" solto nos motivadores
MANIFEST = {
    'Democratização':                'Democratização da cultura no Brasil',
    'Fake News':                      'Desafios legais, sociais e econômicos para o combate às fake news no Brasil',
    'Inteligência Artificial':       'Inteligência Artificial e desenvolvimento da sociedade brasileira',
    'Invisibilidade':                 'Invisibilidade e registro civil: garantia de acesso à cidadania no Brasil',
    'Jovem Senador':                  'Saúde mental nas escolas públicas',
    'Machismo':                       'Machismo e carnaval: não é não!',
    'Novo Ensino Médio':             'Novo ensino médio e melhoria da educação brasileira',
    'Povos Tradicionais':             'Desafios para a valorização de comunidades e povos tradicionais no Brasil',
    'Trabalho Análogo à Escravidão': 'Combate ao trabalho análogo à escravidão no Brasil',
}

# Normaliza as chaves do dicionário 'temas' para corresponder à representação Unicode em 'MANIFEST'
temas = {unicodedata.normalize('NFC', k): v for k, v in temas.items()}

assert set(MANIFEST) == set(temas), f"nomes divergentes: {set(MANIFEST) ^ set(temas)}"

# frase repetida 3x domina o vetor; o trecho de 400 car. é igual para todos e não enviesa
assinaturas = {n: f"{n.replace('_',' ')} {f} {f} {f} {temas[n][:400]}"
               for n, f in MANIFEST.items()}
print("\nassinaturas:")
for n, a in assinaturas.items():
    print(f"  {n:<30} {len(a):>4} car.")

STOP = ['a','o','as','os','de','da','do','das','dos','e','em','no','na','nos','nas','um','uma',
        'para','com','por','que','se','ao','aos','à','às','ou','como','mais','sobre','texto',
        'redacao','tema','proposta','disponivel','acesso','adaptado','fonte']

nomes = list(assinaturas)
vec = TfidfVectorizer(stop_words=STOP, ngram_range=(1, 2), sublinear_tf=True, min_df=1)
M = vec.fit_transform([norm(assinaturas[n]) for n in nomes] + htr['text'].map(norm).tolist())
sim = cosine_similarity(M[len(nomes):], M[:len(nomes)])

htr['tema_pred'] = [nomes[i] for i in sim.argmax(axis=1)]
htr['margem'] = np.sort(sim, axis=1)[:, -1] - np.sort(sim, axis=1)[:, -2]
voto = htr.groupby('lote')['tema_pred'].agg(lambda s: s.value_counts().idxmax())
htr['tema_lote'] = htr['lote'].map(voto)
htr['tema_txt'] = htr['tema_lote'].map(temas)

conc = (htr['tema_pred'] == htr['tema_lote']).groupby(htr['lote']).mean()
diag = pd.DataFrame({'tema': voto, 'concord': conc.round(2),
                     'margem': htr.groupby('lote')['margem'].mean().round(3),
                     'n': htr.groupby('lote').size()})
print("\n", diag.to_string())
print("\nlotes por tema (esperado: 3 a 4 cada):")
print(voto.value_counts().to_string())
print("\n⚠ revisar:", diag[diag.concord < 0.60].index.tolist())

# vocabulário próprio de cada lote — checagem independente do TF-IDF das assinaturas
por_lote = htr.groupby('lote')['text'].apply(lambda s: norm(' '.join(s)))
v2 = TfidfVectorizer(stop_words=STOP, max_features=3000, sublinear_tf=True)
X = v2.fit_transform(por_lote.values)
vocab = np.array(v2.get_feature_names_out())
print("\ntermos característicos por lote:")
for lote, linha in zip(por_lote.index, X.toarray()):
    print(f"  lote {lote:>2} [{voto[lote][:24]:<24}] {', '.join(vocab[linha.argsort()[::-1][:8]])}")