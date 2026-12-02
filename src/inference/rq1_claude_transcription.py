import os
import time
import base64
import pandas as pd
from anthropic import AnthropicVertex
from PIL import Image
import io


def preparar_imagem_base64(caminho_imagem, max_bytes=5 * 1024 * 1024, max_dimensao=2048):
    with Image.open(caminho_imagem) as img:
        img = img.convert("RGB")

        # Redimensiona se a imagem for maior que o necessário
        if max(img.size) > max_dimensao:
            img.thumbnail((max_dimensao, max_dimensao))

        qualidade = 95
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=qualidade)

        # Reduz a qualidade em passos até caber no limite
        while buffer.tell() > max_bytes and qualidade > 20:
            qualidade -= 10
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=qualidade)

        buffer.seek(0)
        imagem_bytes = buffer.read()
        return base64.b64encode(imagem_bytes).decode("utf-8"), "image/jpeg"


inicio = time.time()
# Configurações de caminhos e extensões
extensoes_validas = ('.jpeg', '.jpg', '.png')
caminho_base = './Redacoes_Processadas/'
pasta_destino_drive = './Redacoes_Processadas'
os.makedirs(pasta_destino_drive, exist_ok=True)

caminho_csv_final = os.path.join(pasta_destino_drive, 'name_of_transcription_results.csv')
resultados = []
exibir = False

client = AnthropicVertex(region="global", project_id=os.environ.get("GOOGLE_CLOUD_PROJECT"))
question = "Transcribe the text from this image considering it is written in Portuguese language."
modelo = "claude-opus-5"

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

        caminho_completo = os.path.join(caminho_lote, arquivo)
        ext = os.path.splitext(arquivo)[1].lower()
        mime_type = "image/png" if ext == ".png" else "image/jpeg"

        imagem_b64, mime_type = preparar_imagem_base64(caminho_completo)

        # --- Lógica de repetição (retry com backoff exponencial) ---
        max_tentativas = 5
        tempo_espera = 10  # segundos, dobra a cada nova tentativa
        sucesso = False
        texto_transcrito = ""

        for tentativa in range(1, max_tentativas + 1):
            try:
                message = client.messages.create(
                    model=modelo,
                    max_tokens=1024,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": mime_type,
                                        "data": imagem_b64,
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": question,
                                },
                            ],
                        }
                    ],
                )

                texto_transcrito = "".join(
                    bloco.text for bloco in message.content if bloco.type == "text"
                ).strip()

                if not exibir:
                    print(texto_transcrito)
                    exibir = True

                print(f"Texto transcrito com sucesso para {arquivo}.")
                sucesso = True
                time.sleep(4)  # pausa entre chamadas bem-sucedidas, evita rate limit
                break

            except Exception as e:
                print(f"Tentativa {tentativa}/{max_tentativas} falhou para {arquivo}: {e}")
                if tentativa < max_tentativas:
                    time.sleep(tempo_espera)
                    tempo_espera *= 2  # backoff exponencial: 10s, 20s, 40s, 80s...

        if not sucesso:
            print(f"Falha definitiva ao processar {arquivo} após {max_tentativas} tentativas.")
            texto_transcrito = "[ERRO_FALHA_API]"

        resultados.append({
            'id_imagem': os.path.splitext(arquivo)[0],
            'lote': num_lote,
            'texto_transcrito': texto_transcrito
        })

df_resultados = pd.DataFrame(resultados)
df_resultados.to_csv(caminho_csv_final, index=False, encoding='utf-8')
fim = time.time()
print(f"Tempo total de execução: {fim - inicio:.2f} segundos")
print("\nTranscrição concluída e salva com sucesso!")