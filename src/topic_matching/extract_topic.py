import os
import re
import json
import glob
import pdfplumber

REGRAS = {'Jovem_Senador': ('1. Tema', '2. A tipologia')}   # (início, fim)
PADRAO = ('TEXTOS MOTIVADORES', None)


def extrai(caminho):
    with pdfplumber.open(caminho) as pdf:
        txt = "\n".join((pg.extract_text() or "") for pg in pdf.pages)
    txt = re.sub(r'\n?Guia da Redação \d{4}\s*\d*\n?', '\n', txt)
    nome = re.sub(r'^mec-enem-essays_pdfs_|\.pdf$', '', os.path.basename(caminho))
    ini, fim = REGRAS.get(nome, PADRAO)
    i = txt.find(ini) if ini else 0
    if i < 0:
        print(f"  ⚠ marcador '{ini}' não encontrado em {nome} — usando texto inteiro")
        i = 0
    j = txt.find(fim, i) if fim else -1
    return nome, re.sub(r'\n{3,}', '\n\n', txt[i: j if j > 0 else len(txt)]).strip()


if os.path.exists(ARQ_TEMAS):
    with open(ARQ_TEMAS, 'r', encoding='utf-8') as f:
        temas = json.load(f)
else:
    temas = dict(extrai(p) for p in sorted(glob.glob(PASTA_PDFS + '/*.pdf')))
    with open(ARQ_TEMAS, 'w', encoding='utf-8') as f:
        json.dump(temas, f, ensure_ascii=False, indent=1)

print(f"{len(temas)} temas:")
for n, t in temas.items():
    print(f"  {n:<28} {len(t):>6} car. | {t[:90].replace(chr(10),' ')}...")