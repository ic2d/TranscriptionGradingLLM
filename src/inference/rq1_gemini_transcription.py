import os
import time
import pandas as pd
from google import genai
from google.genai import types

inicio = time.time()
extensoes_validas = ('.jpeg', '.jpg', '.png')

caminho_base = './Redacoes_Processadas/'
pasta_destino_drive = './Redacoes_Processadas'
os.makedirs(pasta_destino_drive, exist_ok=True)

caminho_csv_final = os.path.join(pasta_destino_drive, 'name_of_transcription_results.csv')
resultados = []

chaves_disponiveis = os.environ.get("GEMINI_API_KEY")

for num_lote in range(1, 5):
    caminho_lote = f'{caminho_base}Lote={num_lote}'

    if not os.path.exists(caminho_lote):
        print(f"Erro: a pasta {caminho_lote} não existe.")
        continue

    arquivos = sorted(os.listdir(caminho_lote))
    print(f"Número de arquivos no Lote {num_lote}: {len(arquivos)}")
    client = genai.Client(api_key=chaves_disponiveis)

    for arquivo in arquivos:
        if not arquivo.lower().endswith(extensoes_validas):
            print(f"Ignorado: o arquivo {arquivo} não tem uma extensão válida.")
            continue

        caminho_completo = os.path.join(caminho_lote, arquivo)
        ext = os.path.splitext(arquivo)[1].lower()
        mime_type = "image/png" if ext == ".png" else "image/jpeg"

        with open(caminho_completo, "rb") as f:
            bytes_imagem = f.read()

        part_imagem = types.Part.from_bytes(
            data=bytes_imagem,
            mime_type=mime_type
        )

        try:
            response = client.models.generate_content(
                model='gemini-3.1-flash-lite',
                contents=[
                    part_imagem,
                    "Transcribe the text from this image considering it is written in Portuguese language."],
                config=types.GenerateContentConfig(
                    temperature=0.0,
                ),
            )

            resultados.append({
                'id_imagem': os.path.splitext(arquivo)[0],
                'lote': num_lote,
                'texto_transcrito': response.text
            })

            print(f"Texto transcrito com sucesso para {arquivo}")
            time.sleep(4)

        except Exception as e:
            print(f"Falha na chave: {e}")

df_resultados = pd.DataFrame(resultados)
df_resultados.to_csv(caminho_csv_final, index=False, encoding='utf-8')
fim = time.time()
print(f"Tempo total de execução: {fim - inicio:.2f} segundos")
print("Transcrição concluída e salva com sucesso!")