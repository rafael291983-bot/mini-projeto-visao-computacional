# Cole este codigo numa celula do notebook do Kaggle (dataset ja adicionado)
import cv2, numpy as np
from pathlib import Path

base = Path('/kaggle/input/real-life-industrial-dataset-of-casting-product')
imagens = sorted(base.rglob('*.jpeg')) + sorted(base.rglob('*.jpg'))
print('Imagens encontradas:', len(imagens))

def processar(caminho):
    img = cv2.imread(str(caminho))
    cinza = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (300, 300))
    suave = cv2.GaussianBlur(cinza, (5, 5), 0)
    norm = cv2.normalize(suave, None, 0, 255, cv2.NORM_MINMAX)
    _, limiar = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morf = cv2.morphologyEx(cv2.morphologyEx(limiar, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    bordas = cv2.Canny(norm, 50, 150)
    return cinza, limiar, morf, bordas

# Exemplo: 1 peca com defeito e 1 sem defeito
for rotulo in ['def_front', 'ok_front']:
    exemplo = next(p for p in imagens if rotulo in str(p))
    cinza, limiar, morf, bordas = processar(exemplo)
    painel = np.hstack([cinza, limiar, bordas])
    cv2.imwrite(f'/kaggle/working/painel_{rotulo}.png', painel)
    print(rotulo, 'OK ->', exemplo.name)
print('Paineis salvos em /kaggle/working')
