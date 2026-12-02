import os
import shutil
import cv2
import numpy as np

pasta_base = './images'
pasta_destino = './Dataset_Clusterizado'
template_triangulo = cv2.imread('./templateTriangulo.png', cv2.IMREAD_GRAYSCALE)

block_threshold = 51
C_threshold = 5
fator_kernel_massa = 0.001
THRESHOLD = 2200
fator_vertices = 0.055
LIMITE_AREA_LOTE2 = 0.80
LIMITE_AREA_MINIMA_LOTE1 = 0.10
detector = cv2.QRCodeDetector()

for i in range(1, 5):
    pasta_destino_lote = os.path.join(pasta_destino, f"Lote={i}")
    os.makedirs(pasta_destino_lote, exist_ok=True)


def classificar_lote_1_2_4(imagem_cinza_completa, id_imagem, caminho_arquivo,
                            altura_imagem, largura_imagem):
    imagem_suavizada = cv2.GaussianBlur(imagem_cinza_completa, (5, 5), 0)

    imagem_binarizada = cv2.adaptiveThreshold(imagem_suavizada, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_threshold, C_threshold)

    kernel_limpeza = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    imagem_bin_limpa = cv2.morphologyEx(imagem_binarizada, cv2.MORPH_OPEN, kernel_limpeza)

    tamanho_kernel_massa = max(3, int(largura_imagem * fator_kernel_massa))
    kernel_massa = cv2.getStructuringElement(cv2.MORPH_RECT, (tamanho_kernel_massa, tamanho_kernel_massa))
    imagem_fechada = cv2.morphologyEx(imagem_bin_limpa, cv2.MORPH_CLOSE, kernel_massa)

    contornos, _ = cv2.findContours(imagem_fechada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    area_total = altura_imagem * largura_imagem
    proporcao_area = 0.0
    toca_borda = False

    if contornos:
        contornos = sorted(contornos, key=cv2.contourArea, reverse=True)
        maior_contorno = contornos[0]
        proporcao_area = cv2.contourArea(maior_contorno) / area_total

        x, y, w, h = cv2.boundingRect(maior_contorno)
        toca_borda = x < 10 or y < 10 or x + w > largura_imagem - 10 or y + h > altura_imagem - 10

    if toca_borda or proporcao_area > LIMITE_AREA_LOTE2:
        print(f"foi detectada uma imagem pertencente ao lote 2: {caminho_arquivo}")
        caminho_saida = os.path.join(pasta_destino, 'Lote=2', f'cluster_{id_imagem}.jpeg')
        shutil.copy(caminho_arquivo, caminho_saida)
        print(f"processada com sucesso: {caminho_saida}")
        return

    if proporcao_area >= LIMITE_AREA_MINIMA_LOTE1:
        print(f"foi detectada uma imagem pertencente ao lote 1: {caminho_arquivo} (área={proporcao_area:.2%})")
        caminho_saida = os.path.join(pasta_destino, 'Lote=1', f'cluster_{id_imagem}.jpeg')
        shutil.copy(caminho_arquivo, caminho_saida)
        print(f"processada com sucesso: {caminho_saida}")
        return

    #área muito pequena ou sem contorno relevante --> só aqui a variância decide
    imagem_cinza_float = imagem_cinza_completa.astype(np.float32)
    imagem_blur = cv2.blur(imagem_cinza_float, (10, 10))
    imagem_ao_quadrado = imagem_cinza_float ** 2
    blur_ao_quadrado = cv2.blur(imagem_ao_quadrado, (10, 10))
    mapa_variancia_local = blur_ao_quadrado - imagem_blur ** 2
    variancia = mapa_variancia_local.mean()

    #print(f"{id_imagem}: área={proporcao_area:.2%}, variância={variancia:.2f}")

    if variancia < THRESHOLD:
        print(f"foi detectada uma imagem pertencente ao lote 4: {caminho_arquivo}")
        caminho_saida = os.path.join(pasta_destino, 'Lote=4', f'cluster_{id_imagem}.jpeg')
    else:
        print(f"foi detectada uma imagem pertencente ao lote 1: {caminho_arquivo} (fallback por variância)")
        caminho_saida = os.path.join(pasta_destino, 'Lote=1', f'cluster_{id_imagem}.jpeg')

    shutil.copy(caminho_arquivo, caminho_saida)
    print(f"processada com sucesso: {caminho_saida}")


for i in range(3, 4):
    pasta_lote = os.path.join(pasta_base_drive, f'Lote={i}')

    if not os.path.exists(pasta_lote):
        print(f"AVISO: a pasta {pasta_lote} não foi encontrada!!")
        continue

    for arquivo in sorted(os.listdir(pasta_lote)):
        print(arquivo)
        if not (arquivo.lower().endswith('.jpeg') or arquivo.lower().endswith('.jpg')):
            continue

        id_imagem = os.path.splitext(arquivo)[0]
        caminho_arquivo = os.path.join(pasta_lote, arquivo)
        imagem_original = cv2.imread(caminho_arquivo)

        if imagem_original is None:
            print(f"AVISO: não foi possivel carregar a imagem em {caminho_arquivo}")
            continue

        imagem_cinza_completa = cv2.cvtColor(imagem_original, cv2.COLOR_BGR2GRAY)
        altura_imagem, largura_imagem, _ = imagem_original.shape

        #primeiro tenta obter o qrcode normalmente
        data, bbox, straight_qrcode = detector.detectAndDecode(imagem_cinza_completa)

        #caso nao for identificado nenhum, a imagem é recortada e aplica um threshold
        if not data:
            recorte_qr = imagem_original[0 : int(altura_imagem * 0.4), int(largura_imagem * 0.6) : largura_imagem]
            imagem_recortada_qr = cv2.resize(recorte_qr, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            imagem_cinza_recorte_qr = cv2.cvtColor(imagem_recortada_qr, cv2.COLOR_BGR2GRAY)
            imagem_threshold_qr = cv2.adaptiveThreshold(imagem_cinza_recorte_qr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 65, 2)
            data, bbox, straight_qrcode = detector.detectAndDecode(imagem_threshold_qr)

        #se identificar qrcode, vai pro lote 3
        if data:
            print(f"foi detectada uma imagem pertencente ao lote 3: {caminho_arquivo}")
            caminho_saida = os.path.join(pasta_destino, 'Lote=3', f'cluster_{id_imagem}.jpeg')
            shutil.copy(caminho_arquivo, caminho_saida)
            print(f"processada com sucesso: {caminho_saida}")
            continue

        #se ainda assim nao identificar, tenta achar um triangulo preto na imagem --> lote 3
        #aqui começa o template matching
        w, h = template_triangulo.shape[::-1]

        recorte = imagem_original[int(altura_imagem * 0.05) : int(altura_imagem * 0.20), 0 : int(largura_imagem * 0.15)]
        imagem_cinza_recorte = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)

        h_template, w_template = template_triangulo.shape[:2]
        h_recorte, w_recorte = imagem_cinza_recorte.shape[:2]

        if h_recorte < h_template or w_recorte < w_template:
            escala = max(w_template / w_recorte, h_template / h_recorte) * 1.1  # margem de segurança
            imagem_cinza_recorte = cv2.resize(
                imagem_cinza_recorte, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC
            )

        resultado = cv2.matchTemplate(imagem_cinza_recorte, template_triangulo, cv2.TM_CCOEFF_NORMED)
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(resultado)
        top_left = max_loc
        bottom_right = (top_left[0] + w, top_left[1] + h)

        #calibrar os valores
        if max_val > 0.4:
            regiao_match = imagem_cinza_recorte[top_left[1] : bottom_right[1], top_left[0] : bottom_right[0]]
            _, regiao_binaria = cv2.threshold(regiao_match, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            total_pixels = regiao_binaria.shape[0] * regiao_binaria.shape[1]
            pixels_brancos = cv2.countNonZero(regiao_binaria)
            proporcao_preto = 1 - (pixels_brancos / total_pixels)
            print(f"proporcao preta: {proporcao_preto}%")

            if 0.25 <= proporcao_preto <= 0.65:
                print(f"foi detectada uma imagem pertencente ao lote 3: {caminho_arquivo}")
                caminho_saida = os.path.join(pasta_destino, 'Lote=3', f'cluster_{id_imagem}.jpeg')
                shutil.copy(caminho_arquivo, caminho_saida)
                print(f"processada com sucesso: {caminho_saida}")
            else:
              classificar_lote_1_2_4(imagem_cinza_completa, id_imagem, caminho_arquivo, altura_imagem, largura_imagem)
        else:
            classificar_lote_1_2_4(imagem_cinza_completa, id_imagem, caminho_arquivo, altura_imagem, largura_imagem)