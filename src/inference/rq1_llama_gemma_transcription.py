import os
import time
import pandas as pd
from google import genai
from google.genai import types

# Configurações de caminhos e extensões
inicio = time.time()
extensoes_validas = ('.jpeg', '.jpg', '.png')
caminho_base = './Redacoes_Processadas/'
pasta_destino_drive = './Redacoes_Processadas'
os.makedirs(pasta_destino_drive, exist_ok=True)

model = "meta/llama-4-maverick-17b-128e-instruct-maas" 
# model = "google/gemma-4-26b-a4b-it"                     

nome_modelo_arquivo = model.split("/")[-1]
caminho_csv_final = os.path.join(pasta_destino_drive, f'name_of_transcription_results.csv')

# Carrega resultados já existentes, se houver
if os.path.exists(caminho_csv_final):
    df_existente = pd.read_csv(caminho_csv_final)
    ids_processados = set(df_existente['id_imagem'])
else:
    df_existente = pd.DataFrame(columns=['id_imagem', 'lote', 'texto_transcrito'])
    ids_processados = set()
resultados = []

# Inicializa o cliente Vertex AI
client = genai.Client(vertexai=True, project=os.environ.get("GOOGLE_CLOUD_PROJECT"), location="global")
question = "Transcribe the text from this image considering it is written in Portuguese language."

for num_lote in range(1, 5):
    caminho_lote = f'{caminho_base}Lote={num_lote}'

    if not os.path.exists(caminho_lote):
        print(f"Erro: a pasta {caminho_lote} não existe.")
        continue

    arquivos = sorted(os.listdir(caminho_lote))
    print(f"\nLote {num_lote} ({len(arquivos)} arquivos)")

    for arquivo in arquivos:
        if not arquivo.lower().endswith(extensoes_validas):
            print(f"Ignorado: o arquivo {arquivo} não tem uma extensão válida.")
            continue
        id_imagem = os.path.splitext(arquivo)[0]
        caminho_completo = os.path.join(caminho_lote, arquivo)
        ext = os.path.splitext(arquivo)[1].lower()
        mime_type = "image/png" if ext == ".png" else "image/jpeg"

        with open(caminho_completo, "rb") as f:
            bytes_imagem = f.read()

        part_imagem = types.Part.from_bytes(
            data=bytes_imagem,
            mime_type=mime_type
        )

        texto_transcrito = ""

        # --- Lógica de Repetição (Retry) ---
        max_tentativas = 5
        tempo_espera = 10  # Tempo inicial de espera em segundos se der erro
        sucesso = False
        for tentativa in range(1, max_tentativas + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=[
                        part_imagem,
                        question
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.0
                    ),
                )

                texto_transcrito = response.text.strip() if response.text else ""
                resultados.append({
                    'id_imagem': os.path.splitext(arquivo)[0],
                    'lote': num_lote,
                    'texto_transcrito': texto_transcrito
                })
                print(f"Texto transcrito com sucesso para {arquivo}.")
                sucesso = True
                break  # Sai do loop de retentativas pois deu certo

            except Exception as e:
                # Verifica se é o erro 429 de cota excedida
                if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                    print(f"[Cota Excedida] Tentativa {tentativa}/{max_tentativas} falhou para {arquivo}. Aguardando {tempo_espera}s...")
                    time.sleep(tempo_espera)
                else:
                    # Se for outro tipo de erro (ex: imagem corrompida), interrompe o retry
                    print(f"Erro fatal ao processar {arquivo}: {e}")
                    break

        if not sucesso:
            print(f"Falha definitiva ao processar o arquivo {arquivo} após {max_tentativas} tentativas.")

        time.sleep(4)

df_novos = pd.DataFrame(resultados)
df_final = pd.concat([df_existente, df_novos], ignore_index=True)
df_final.to_csv(caminho_csv_final, index=False, encoding='utf-8')
fim = time.time()
print(f"Tempo total de execução: {fim - inicio:.2f} segundos")
print("\nTranscrição concluída e salva com sucesso!")