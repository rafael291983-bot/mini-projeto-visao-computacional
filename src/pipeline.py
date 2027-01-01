"""
Mini-Projeto M2S07 - Pre-processamento de imagens para inspecao de qualidade
Pecas metalicas fundidas (dataset Kaggle: Real-life Industrial Dataset of Casting Product)

Pipeline: leitura -> escala de cinza -> redimensionamento -> suavizacao (Gaussiano)
-> normalizacao -> limiarizacao (Otsu) -> morfologia -> deteccao de bordas (Canny)
-> salvamento padronizado.
"""
from pathlib import Path
import cv2
import numpy as np

TAMANHO = (300, 300)  # largura x altura padrao das imagens do dataset


def processar(caminho: Path) -> dict:
    img = cv2.imread(str(caminho))
    if img is None:
        raise ValueError(f"Nao foi possivel ler {caminho}")

    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cinza = cv2.resize(cinza, TAMANHO)
    suave = cv2.GaussianBlur(cinza, (5, 5), 0)
    normalizada = cv2.normalize(suave, None, 0, 255, cv2.NORM_MINMAX)

    _, limiar = cv2.threshold(normalizada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morfologia = cv2.morphologyEx(limiar, cv2.MORPH_CLOSE, kernel)
    morfologia = cv2.morphologyEx(morfologia, cv2.MORPH_OPEN, kernel)

    bordas = cv2.Canny(normalizada, 50, 150)

    return {
        "original": img,
        "cinza": cinza,
        "suave": suave,
        "normalizada": normalizada,
        "limiar": limiar,
        "morfologia": morfologia,
        "bordas": bordas,
    }


def salvar_resultados(resultado: dict, nome_base: str, pasta_saida: Path) -> None:
    pasta_saida.mkdir(parents=True, exist_ok=True)
    for etapa, imagem in resultado.items():
        cv2.imwrite(str(pasta_saida / f"{nome_base}_{etapa}.png"), imagem)
    # Painel antes/depois para o relatorio e o video
    painel = np.hstack([resultado["cinza"], resultado["limiar"], resultado["bordas"]])
    cv2.imwrite(str(pasta_saida / f"{nome_base}_painel.png"), painel)


def main(pasta_entrada="dados/brutos", pasta_saida="dados/processadas"):
    entrada, saida = Path(pasta_entrada), Path(pasta_saida)
    imagens = sorted(p for p in entrada.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not imagens:
        print(f"Nenhuma imagem em {entrada}. Baixe o dataset do Kaggle e coloque as pastas aqui.")
        return
    for caminho in imagens:
        classe = caminho.parent.name  # ex.: def_front / ok_front
        resultado = processar(caminho)
        salvar_resultados(resultado, caminho.stem, saida / classe)
        print(f"OK {classe}/{caminho.name}")
    print(f"Total processado: {len(imagens)} imagens -> {saida}")


if __name__ == "__main__":
    main()
