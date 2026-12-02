import pandas as pd
import jiwer

df_transcricoes = pd.read_csv('./Redacoes_Processadas/name_of_transcription_results.csv')
padrao = r"(?:segmentada_limpa_)?([\d]+)\.([\d]+)"
df_transcricoes['id_imagem'] = df_transcricoes['id_imagem'].astype(str).str.replace(padrao, r"images/Lote=\1/\2.jpeg", regex=True)
df_transcricoes = df_transcricoes.rename(columns={'id_imagem': 'path'})

df_gabarito = pd.read_parquet('./Redacoes_Processadas/dataset.parquet')
df_final = pd.merge(df_transcricoes, df_gabarito, on='path', how='inner')


# Função de cálculo
def calcular_metricas(ref, hyp):
    if pd.isna(ref) or pd.isna(hyp) or str(hyp).strip() == "" or str(ref).strip() == "":
        return pd.Series([None, None, None, None, None, None])

    ref = str(ref).lower().strip()
    hyp = str(hyp).lower().strip()

    try:
        # Exact Match
        medidas_palavras = jiwer.process_words(ref, hyp)
        total_palavras = medidas_palavras.hits + medidas_palavras.substitutions + medidas_palavras.deletions
        exact_match = (medidas_palavras.hits / total_palavras) if total_palavras > 0 else 0.0

        # WER
        wer = medidas_palavras.wer

        # CER
        cer = jiwer.cer(ref, hyp)

        medidas_char = jiwer.process_characters(ref, hyp)
        tp = medidas_char.hits
        fp = medidas_char.insertions + medidas_char.substitutions
        fn = medidas_char.deletions + medidas_char.substitutions

        # Precisão, Recall e F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        return pd.Series([exact_match, wer, cer, precision, recall, f1])

    except ValueError:
        return pd.Series([None, None, None, None, None, None])


colunas_metricas = ['exact_match', 'wer', 'cer', 'precision', 'recall', 'f1']
df_final[colunas_metricas] = df_final.apply(lambda row: calcular_metricas(row['text'], row['texto_transcrito']), axis=1)
# Cria uma nova coluna extraindo qual é o lote a partir do 'path'
# Exemplo: de "images/Lote=3/10.jpeg" ele extrai "3"
df_final['lote'] = df_final['path'].str.extract(r'Lote=(\d+)')

# Calcula as médias agrupadas por lote
metricas_por_lote = df_final.groupby('lote')[colunas_metricas].mean() * 100

print(metricas_por_lote)
print(f"Exact Match (%): {df_final['exact_match'].mean() * 100:.2f}%")
print(f"Word Error Rate (WER) global: {df_final['wer'].mean() * 100:.2f}%")
print(f"Character Error Rate (CER) global: {df_final['cer'].mean() * 100:.2f}%")
print(f"Precision: {df_final['precision'].mean() * 100:.2f}%")
print(f"Recall: {df_final['recall'].mean() * 100:.2f}%")
print(f"F1-score: {df_final['f1'].mean() * 100:.2f}%")