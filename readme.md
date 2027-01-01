# Mini-Projeto Avaliativo M2S07 — Pré-processamento de Imagens para Inspeção de Qualidade

**Curso:** Machine Learning Clássico e Visão Computacional Aplicada (SENAI/SC)
**Aluno:** Rafael Antonio Benta

## Objetivo

Desenvolver um pipeline em Python com OpenCV que prepare imagens de peças metálicas
fundidas para uma etapa futura de classificação, evidenciando ranhuras e defeitos
estruturais. O foco é o tratamento das imagens, não a classificação.

## Base de dados

[Real-life Industrial Dataset of Casting Product](https://www.kaggle.com/datasets/ravirajsinh45/real-life-industrial-dataset-of-casting-product)
(Kaggle) — imagens de peças com defeito (`def_front`) e sem defeito (`ok_front`),
300×300 pixels, em escala de cinza.

## Pipeline (`src/pipeline.py`)

1. **Leitura** da imagem com OpenCV
2. **Escala de cinza** — reduz canais e foca na intensidade
3. **Redimensionamento** padronizado para 300×300
4. **Suavização** com filtro Gaussiano 5×5 — reduz ruído
5. **Normalização** para a faixa 0–255
6. **Limiarização de Otsu** — separa peça e fundo automaticamente
7. **Operações morfológicas** (fechamento e abertura, kernel elíptico 5×5) — remove
   ruídos pequenos e fecha falhas
8. **Detecção de bordas (Canny 50/150)** — destaca contornos e ranhuras
9. **Salvamento padronizado** de cada etapa + painel antes/depois

## Como executar

```bash
pip install opencv-python numpy
# baixar o dataset do Kaggle e colocar as pastas em dados/brutos/
python src/pipeline.py
```

Os resultados são gravados em `dados/processadas/<classe>/`, com nome consistente
(`<imagem>_<etapa>.png` e `<imagem>_painel.png`).

## Organização (sprints)

- Sprint 1 — organização: pastas, repositório GitHub, quadro de tarefas
- Sprint 2 — aquisição e exploração dos dados
- Sprint 3 — pré-processamento (cinza, tamanho, suavização, normalização)
- Sprint 4 — realce e segmentação (Otsu, morfologia, Canny)
- Sprint 5 — salvamento e documentação
- Sprint 6 — vídeo de apresentação e readme final

## Resultados

Base explorada: **8.648 imagens**. O pipeline foi executado no Google Colab e os
painéis antes/depois (cinza → limiar → bordas) foram gerados para uma peça de cada
classe:

- Peça com defeito (`cast_def_0_0.jpeg`): `docs/painel_def_front.png` — contornos
  irregulares e ranhuras evidentes nas bordas detectadas.
- Peça sem defeito (`cast_ok_0_1018.jpeg`): `docs/painel_ok_front.png` — bordas
  suaves e contínuas.

## Links

- Repositório: https://github.com/rafael291983-bot/mini-projeto-visao-computacional
- Vídeo de apresentação: (link do Drive)
