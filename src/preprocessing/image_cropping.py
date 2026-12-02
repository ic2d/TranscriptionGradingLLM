import os
import cv2
import numpy as np

def avaliar_iluminacao(imagem_bgr):
    hsv = cv2.cvtColor(imagem_bgr, cv2.COLOR_BGR2HSV)

    # Matiz, Saturation, Value
    _, _, v = cv2.split(hsv)

    brilho_medio = np.mean(v)

    return brilho_medio

def valida_geometria(altura, largura, imagem, x_ini_temp, x_fim_temp, y_ini_temp, y_fim_temp):
    area_total_orig = altura * largura

    y_ini_temp = max(0, y_ini_temp)
    y_fim_temp = min(altura, y_fim_temp)
    x_ini_temp = max(0, x_ini_temp)
    x_fim_temp = min(largura, x_fim_temp)

    # Valida a geometria
    if not (x_ini_temp >= x_fim_temp or y_ini_temp >= y_fim_temp or (x_fim_temp - x_ini_temp) < 100 or (y_fim_temp - y_ini_temp) < 100):
        x_inicio, y_inicio, x_fim, y_fim = int(x_ini_temp), int(y_ini_temp), int(x_fim_temp), int(y_fim_temp)
        area_redacao = imagem[y_inicio:y_fim, x_inicio:x_fim]

        if area_redacao.size > area_total_orig * 0.7:
            return True, x_inicio, y_inicio, x_fim, y_fim

    return False, None, None, None, None

def dados_segmentacao(imagem, altura, largura, template, threshold):
    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    w, h = template.shape[::-1]

    res = cv2.matchTemplate(imagem_cinza, template, cv2.TM_CCOEFF_NORMED)
    loc = np.where(res >= threshold)

    pontos_detectados = list(zip(*loc[::-1]))

    corte_valido = False
    x_inicio, y_inicio, x_fim, y_fim = None, None, None, None

    if len(pontos_detectados) >= 4:
        pontosQ = np.array(pontos_detectados)

        # Somas para delimitar os maiores X e Y (base direita), e os menores X e Y (topo esquerdo)
        somaQ = pontosQ.sum(axis=1)
        topo_esquerdoQ = pontosQ[np.argmin(somaQ)]
        base_direitaQ = pontosQ[np.argmax(somaQ)]

        x_ini_temp = topo_esquerdoQ[0] - w
        y_ini_temp = int(topo_esquerdoQ[1] + h/2)
        x_fim_temp = base_direitaQ[0] + 2*w
        y_fim_temp = base_direitaQ[1]

        corte_valido, x_inicio, y_inicio, x_fim, y_fim = valida_geometria(altura, largura, imagem, x_ini_temp, x_fim_temp, y_ini_temp, y_fim_temp)

    if not corte_valido and len(pontos_detectados) >= 1:
        limite_y_topo = altura * 0.15
        pontos_validos = [pt for pt in pontos_detectados if pt[1] < limite_y_topo]

        if len(pontos_validos) >= 1:
            pontosT = np.array(pontos_detectados)

            # Filtra o melhor ponto (menor soma x+y)
            # O ponto mais acima é o melhor para corte
            somaT = pontosT.sum(axis=1)
            ponto_ancora = pontosT[np.argmin(somaT)]

            x_ancora = ponto_ancora[0]
            y_ancora = ponto_ancora[1]

            margem_inferior = 120

            x_ini_temp = x_ancora - w
            y_ini_temp = int(y_ancora + h/2)
            x_fim_temp = largura
            y_fim_temp = altura - margem_inferior

            corte_valido, x_inicio, y_inicio, x_fim, y_fim = valida_geometria(altura, largura, imagem, x_ini_temp, x_fim_temp, y_ini_temp, y_fim_temp)

    if corte_valido:
        return corte_valido, x_inicio, y_inicio, x_fim, y_fim
    else:
        return corte_valido, None, None, None, None

def seg_lote_1_2(imagem, altura, largura):
    area_total = altura * largura
    imagem_cinza = cv2.cvtColor(imagem, cv2.COLOR_BGR2GRAY)
    imagem_suavizada = cv2.GaussianBlur(imagem_cinza, (5, 5), 0)

    imagem_binarizada = cv2.adaptiveThreshold(
        imagem_suavizada, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
        51, 5
    )

    kernel_limpeza = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    imagem_bin_limpa = cv2.morphologyEx(imagem_binarizada, cv2.MORPH_OPEN, kernel_limpeza)

    #kernel de fechamento proporcional a largura
    tamanho_kernel_massa = max(3, int(largura * 0.001))
    kernel_massa = cv2.getStructuringElement(cv2.MORPH_RECT, (tamanho_kernel_massa, tamanho_kernel_massa))
    imagem_fechada = cv2.morphologyEx(imagem_bin_limpa, cv2.MORPH_CLOSE, kernel_massa)

    contornos, _ = cv2.findContours(imagem_fechada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    imagem_alinhada = None

    if contornos:
        contornos = sorted(contornos, key=cv2.contourArea, reverse=True)
        maior_contorno = contornos[0]
        area_maior = cv2.contourArea(maior_contorno)

        if area_maior > (area_total * 0.20):
            retangulo = cv2.minAreaRect(maior_contorno)
            aproximacao = cv2.boxPoints(retangulo)

            pontos_tortos = aproximacao.reshape(4, 2)
            rect = np.zeros((4, 2), dtype="float32")

            soma = pontos_tortos.sum(axis=1)
            rect[0] = pontos_tortos[np.argmin(soma)]
            rect[2] = pontos_tortos[np.argmax(soma)]

            diff = np.diff(pontos_tortos, axis=1)
            rect[1] = pontos_tortos[np.argmin(diff)]
            rect[3] = pontos_tortos[np.argmax(diff)]

            (tl, tr, br, bl) = rect
            larguraA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
            larguraB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
            max_largura = max(int(larguraA), int(larguraB))

            alturaA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
            alturaB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
            max_altura = max(int(alturaA), int(alturaB))

            pontos_destino = np.array([
                [0, 0],
                [max_largura - 1, 0],
                [max_largura - 1, max_altura - 1],
                [0, max_altura - 1]
            ], dtype="float32")

            matriz = cv2.getPerspectiveTransform(rect, pontos_destino)
            imagem_alinhada = cv2.warpPerspective(imagem, matriz, (max_largura, max_altura))

    if imagem_alinhada is None:
        imagem_alinhada = imagem.copy()


    img_alinhada_cinza = cv2.cvtColor(imagem_alinhada, cv2.COLOR_BGR2GRAY)
    _, img_alinhada_bin = cv2.threshold(img_alinhada_cinza, 150, 255, cv2.THRESH_BINARY_INV)
    altura_total, largura_total = img_alinhada_bin.shape

    kernel_vert = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 50))
    linhas_vert = cv2.morphologyEx(img_alinhada_bin, cv2.MORPH_OPEN, kernel_vert)

    contornos_v, _ = cv2.findContours(linhas_vert, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    x_corte = 0
    for cnt in contornos_v:
        x_linha, _, _, h_linha = cv2.boundingRect(cnt)

        if h_linha > (altura_total * 0.5) and (largura_total * 0.03) < x_linha < (largura_total * 0.15):
            x_corte = x_linha
            break

    if x_corte == 0:
        x_corte = int(largura_total * 0.04)

    return imagem_alinhada[:, x_corte:]

def seg_lote_3(imagem, altura, largura):
    threshold = 0.0
    sucesso_nesta_imagem = False

    for temp in templates:
        threshold = 0.6 if np.array_equal(temp, template_triangulo) else 0.5

        corte_valido, x_inicio, y_inicio, x_fim, y_fim = dados_segmentacao(imagem, altura, largura, temp, threshold)

        if corte_valido:
            return imagem_original[y_inicio:y_fim, x_inicio:x_fim]

    if not sucesso_nesta_imagem:
        return None

if __name__ == '__main__':
    pasta_base_drive = './Dataset_Clusterizado'
    pasta_destino_drive = './Redacoes_Processadas'

    template_quadradoF = cv2.imread('./template_quadradoF.png', cv2.IMREAD_GRAYSCALE)
    template_quadrado = cv2.imread('./template_quadrado.png', cv2.IMREAD_GRAYSCALE)
    template_triangulo = cv2.imread('./template_triangulo.png', cv2.IMREAD_GRAYSCALE)
    assert template_quadradoF is not None and template_quadrado is not None and template_triangulo is not None, "file template could not be read, check with os.path.exists()"

    templates = [template_quadrado, template_triangulo, template_quadradoF]

    for i in range(4, 5):
        pasta_lote = os.path.join(pasta_base_drive, f'Lote={i}')

        if not os.path.exists(pasta_lote):
            print(f"Aviso: A pasta {pasta_lote} não foi encontrada. Pulando...")
            continue

        pasta_destino_lote = os.path.join(pasta_destino_drive, f'Lote={i}')
        os.makedirs(pasta_destino_lote, exist_ok=True)

        for arquivo in sorted(os.listdir(pasta_lote)):
            if not (arquivo.lower().endswith('.jpeg') or arquivo.lower().endswith('.jpg')):
                continue

            id_imagem = os.path.splitext(arquivo)[0]

            caminho_arquivo_drive = os.path.join(pasta_lote, arquivo)
            imagem_original = cv2.imread(caminho_arquivo_drive)

            if imagem_original is None:
                print(f"Erro: Não foi possível carregar: {caminho_arquivo_drive}")
                continue

            altura, largura = imagem_original.shape[:2]
            nivel_luz = avaliar_iluminacao(imagem_original)
            if nivel_luz < 200:
                print(nivel_luz)
                imagem_original = cv2.convertScaleAbs(imagem_original, alpha=1, beta=80)

            caminho_saida = os.path.join(pasta_destino_lote, f'segmentada_limpa_{arquivo}')

            imagem_final = None
            if i == 1 or i == 2:
                imagem_final = seg_lote_1_2(imagem_original, altura, largura)
            elif i == 3:
                imagem_final = seg_lote_3(imagem_original, altura, largura)
            else:
                imagem_final = imagem_original

            if imagem_final is not None:
                cv2.imwrite(caminho_saida, imagem_final)
            else:
                print(f"Segmentação de {id_imagem} do lote {i} não foi executada. Preservando imagem original")
                cv2.imwrite(caminho_saida, imagem_original)

            print(f"Processada com sucesso: {caminho_saida}")

    print("Segmentação concluída")