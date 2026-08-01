# -*- coding: utf-8 -*-
"""Recria assets/img/ondas.png: um pedaço da folha-modelo que se repete sem emenda.

A folha-modelo ("Base white.png") não é tileável — repetida, mostra quebras. Aqui
o período real do desenho é medido com precisão subpixel (dx ~= 198, dy ~= 115:
o padrão alterna escamas grandes e pequenas, por isso o período horizontal é 198
e não 99 — 99 é um mínimo falso que corta as escamas grandes ao meio), recorta-se
exatamente um período de uma área limpa da folha (longe do logo, da faixa vermelha
e do rodapé) e as DUAS costuras são validadas: o gradiente na junção precisa ficar
abaixo do gradiente interno típico do próprio padrão, senão a emenda apareceria.

Uso: python3 assets/gerar-ondas.py
"""
import os

import numpy as np
from PIL import Image

AQUI = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(AQUI, os.pardir, "Base white.png")
SAIDA = os.path.join(AQUI, "img", "ondas.png")

LARG, ALT = 198, 115          # tamanho do tile gerado (um período do desenho)
FAIXA_DX = (194.0, 202.0)     # onde procurar o período horizontal
FAIXA_DY = (111.0, 119.0)     # ... e o vertical
AREA = (300, 430, 596, 890)   # x0, y0, x1, y1 — área da folha só com ondas

A = np.asarray(Image.open(BASE).convert("RGB"), dtype=np.float64)
ALTURA, LARGURA, _ = A.shape


def amostra(ys, xs):
    """Reamostragem bilinear nas coordenadas fracionárias ys (linhas) x xs (colunas)."""
    y0 = np.clip(np.floor(ys).astype(int), 0, ALTURA - 2)
    x0 = np.clip(np.floor(xs).astype(int), 0, LARGURA - 2)
    fy = (ys - y0)[:, None, None]
    fx = (xs - x0)[None, :, None]
    p00, p01 = A[y0][:, x0], A[y0][:, x0 + 1]
    p10, p11 = A[y0 + 1][:, x0], A[y0 + 1][:, x0 + 1]
    return (p00 * (1 - fy) * (1 - fx) + p01 * (1 - fy) * fx +
            p10 * fy * (1 - fx) + p11 * fy * fx)


def recorta(x0, y0):
    ys = y0 + np.arange(ALT, dtype=float) * (PY / ALT)
    xs = x0 + np.arange(LARG, dtype=float) * (PX / LARG)
    return amostra(ys, xs)


def costuras(t):
    """(junção horizontal, junção vertical, gradiente interno em x, em y)."""
    return (np.abs(t[:, 0] - t[:, -1]).mean(),
            np.abs(t[0, :] - t[-1, :]).mean(),
            np.abs(np.diff(t, axis=1)).mean(),
            np.abs(np.diff(t, axis=0)).mean())


# 1. período do desenho, com precisão subpixel
ax0, ay0, ax1, ay1 = AREA


def erro_periodo(px, py):
    ys = np.arange(ay0, ay1 - py - 2, 2, dtype=float)
    xs = np.arange(ax0, ax1 - px - 2, 2, dtype=float)
    return np.abs(amostra(ys, xs) - amostra(ys + py, xs + px)).mean()


_, PX, PY = min((erro_periodo(px, py), px, py)
                for px in np.arange(FAIXA_DX[0], FAIXA_DX[1] + 0.01, 0.25)
                for py in np.arange(FAIXA_DY[0], FAIXA_DY[1] + 0.01, 0.25))
print("periodo do padrao: dx=%.2f  dy=%.2f" % (PX, PY))

# 2. origem, dentro da área limpa, que deixa as duas costuras mais discretas
candidatos = [(x0, y0)
              for y0 in range(ay0, int(ay1 - PY - 2), 3)
              for x0 in range(ax0, int(ax1 - PX - 2), 3)]
melhor = None
for x0, y0 in candidatos:
    gh, gv, gxi, gyi = costuras(recorta(x0, y0))
    custo = max(gh - gxi, 0) + max(gv - gyi, 0)
    if melhor is None or custo < melhor[0]:
        melhor = (custo, x0, y0)
_, X0, Y0 = melhor
tile = recorta(X0, Y0)

# 3. validação das duas direções
gh, gv, gxi, gyi = costuras(tile)
print("origem do recorte: x=%d y=%d" % (X0, Y0))
print("costura horizontal %.2f  (gradiente interno %.2f)" % (gh, gxi))
print("costura vertical   %.2f  (gradiente interno %.2f)" % (gv, gyi))
if gh > gxi or gv > gyi:
    raise SystemExit("emenda visivel: ajuste FAIXA_DX/FAIXA_DY ou AREA")

Image.fromarray(np.clip(tile, 0, 255).astype(np.uint8)).save(SAIDA)
print("gravado:", SAIDA)
print("cor media do tile: #%02x%02x%02x" % tuple(int(round(c)) for c in tile.reshape(-1, 3).mean(axis=0)))
