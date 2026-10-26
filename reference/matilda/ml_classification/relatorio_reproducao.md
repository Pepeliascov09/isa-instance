# Reprodução de Muñoz, Villanova, Baatar & Smith-Miles (2018) com o engine

Artigo: *Instance spaces for machine learning classification*, Machine Learning
107:109-147, doi:10.1007/s10994-017-5629-5 (`paper.pdf`). Dados: `metadata.csv`
(235 instâncias, 10 features, 10 algoritmos, `algo_*` = taxa de erro). Feito em
2026-10-26, branch `matilda-validation`, instancespace 0.3.0.

## Veredito

1. **Reproduzimos parcialmente.** O PILOT do artigo foi reproduzido exatamente pela execução fiel (c): os 19 R² publicados (diferença máxima 0.0005), o erro 1865.73 contra 1865.8 e a instância isolada.
2. A matriz de (c) é a do artigo a menos de uma transformação linear 2×2 (residual 0.001), não a menos de rotação (Procrustes ortogonal: 0.437). O PILOT só define a projeção a menos de qualquer transformação linear invertível.
3. A Tabela 6 (footprints) não foi reproduzida. O TRACE de 2018 (Algoritmo 1: δ, Δ, ρ) não tem equivalente no instancespace, a normalização "pela envoltória convexa" (11.6685 / 19.8827) não se reproduz e o TRACE do instancespace depende da escala que o PILOT escolhe.

## Como reproduzir

```bash
.venv-isa/bin/python scripts/run_mlc2018.py --ablation --check-determinism   # runs/mlc_*
.venv-isa/bin/python scripts/compare_matilda.py --paper-only                 # tabelas abaixo
.venv-isa/bin/python scripts/compare_matilda.py --paper-only \
    --runs runs/mlc_library_defaults runs/mlc_ablation/0*                     # cadeia
.venv-isa/bin/python -m pytest tests/test_mlc2018.py
```

`runs/` é ignorada pelo git: as execuções são regeradas pelo script (cada uma
leva ~15 s).

## PASSO 0: referência do artigo e correções da transcrição

`paper_reference.json` guarda a matriz A, os R², a Tabela 6, as opções do PILOT
e do TRACE e a instância isolada, cada valor com página do periódico, página do
PDF (página = PDF + 108) e seção. Conferi cada número contra o PDF: texto
extraído com pypdf, e a Eq. (7), as Fig. 2/3 e a Tabela 6 também por imagem
renderizada.

**Nenhum número da transcrição estava errado.** Os 20 coeficientes de A, os R²,
as 36 células da Tabela 6, as opções e as coordenadas batem com o PDF.
Precisões e correções de contexto:

| # | transcrição | o que o PDF diz |
|---|---|---|
| 1 | "extraído das seções 4, 6 e 7" | a regra ER ≤ 0.2 é a Eq. (1) da **seção 5** (p. 125); a definição de R² também está na seção 5 (o próprio artigo diz "Sect. 4" na p. 128, por engano); o algoritmo do TRACE está no **Apêndice B** (p. 143) |
| 2 | R² só de N1, H(X)max, KNN, QDA e a mediana | os títulos dos painéis das Fig. 2 (p. 129) e 3 (p. 130) dão o R² de 19 das 20 variáveis; estão todos no JSON |
| 3 | (implícito) R² de N4 | **não é publicado**: o painel (j) da Fig. 2 repete o painel (h) (título "L2 \| R²=0.655" e os mesmos pontos). A mediana 0.650 das 20 variáveis implica R²(N4) ≤ 0.645; os dados dão 0.515 |
| 4 | β-easy e β-hard junto da Tabela 6 | estão no bloco de colunas "Best algorithm" (p. 132); os valores conferem |
| 5 | "H(X)max e N4 sem transformação" | o artigo só lista os transformados; "sem transformação" é a leitura natural, confirmada pelos R² |
| 6 | "normalizado para N(0,1)" | o artigo não diz o ddof. **ddof = 1** (zscore do MATLAB) reproduz o erro 1865.8; ddof = 0 dá 1873.7 |
| 7 | "F4 escalado para [−0.99999, 0.99999]" | o artigo não diz o intervalo de origem. O mínimo/máximo da coluna é o único que funciona: o máximo no arquivo é 1.000000119 (resíduo de float32), e o intervalo teórico [0, 1] levaria a atanh(>1) = NaN |
| 8 | "envoltória convexa (área 11.6685, densidade 19.8827)" | é o que o texto diz (p. 133), mas 11.6685 × 19.8827 = 232.0 instâncias, não 235. Com o Z do próprio artigo, a envoltória convexa tem área 14.925, e o Algoritmo 1 lido literalmente dá 13.388 (235 instâncias). Não reproduzido |
| 9 | critério de seleção \|0.7\| / \|0.3\| | a Tabela 1 do suplementar (e os dados) violam o critério em 3 casos: corr(F3, F4) = 0.71, corr(L2, N1) = 0.75 e H(X)max com \|corr\| máxima de 0.27 com o desempenho |
| 10 | "30 reinícios" | 30 execuções do BIPOP-CMA-ES de pontos aleatórios, com no máximo 10⁵ avaliações cada (p. 128); erro médio 1.8658e3, desvio 2.1e−12 |
| 11 | "PILOT é definido só a menos de rotação" | o Apêndice A diz que o ótimo tem infinitas soluções. Trocar A por M·A e B por B·M⁻¹ não muda o erro para **qualquer** M invertível 2×2 (escala e cisalhamento inclusive). Verificado: veja o PASSO 4 |

Suplementar: o link do artigo (`users.monash.edu.au/.../supplementary.pdf`)
dá HTTP 403; o ESM da Springer está no URL anotado no JSON. A Tabela 1 dele é a
correlação de Pearson do `metadata.csv` bruto (diferença máxima de 0.005). A
entrada H(X)max × N1 aparece como 0.21 numa linha e 0.12 na outra; os dados
dão 0.121.

## PASSO 1: inspeção do metadata

- **Features, 10/10**, na ordem da Eq. (7): `Max_Normalized_Entropy_attributes`
  = H(X)max, `Normalized_Entropy_Class_Attribute` = Hc,
  `Mean_Mutual_Information_Attribute_Class` = MCX, `ErrorRate_Decision_Node` =
  DNER, `WeightedDist_StdDev` = SD(ν), `Max_Feature_Efficiency_F3` = F3,
  `Collective_Feature_Efficiency_F4` = F4,
  `Training_Error_Linear_Classifier_L2` = L2,
  `Fraction_Points_Class_Boundary_N1` = N1,
  `Nonlinearity_Nearest_Neighbor_Classifier_N4` = N4. A prova do mapeamento é
  que A aplicada nessa ordem reproduz os R² e a instância isolada.
- **ER por algoritmo** (mín / máx / média): NB 0 / 0.572 / 0.173; LDA 0.0004 /
  0.990 / 0.205; QDA 0.005 / 0.990 / 0.379; CART 0 / 0.500 / 0.136; J48 0 /
  0.533 / 0.127; KNN 0 / 0.460 / 0.131; L-SVM 0 / 0.769 / 0.134; poly-SVM 0.0007
  / 0.769 / 0.195; RBF-SVM 0 / 0.769 / 0.133; RF 0 / 0.952 / 0.154.
- **ER ≥ 0.95**: 8 pares em 6 instâncias. bach (QDA e RF 0.9518), isolet (QDA
  0.9615), leaf (QDA 0.966), onehund_mar (QDA 0.99), onehund_sha (LDA e QDA
  0.99) e onehund_tex (QDA 0.99). **Nem o artigo nem o suplementar falam de
  falhas ou de valores marcadores** (busquei "fail", "error", "time", "missing"
  e os valores). Observação aritmética, não conclusão: 0.99 = 1 − 1/100 e
  0.9615 = 1 − 1/26 são o erro de um classificador que prevê uma única classe
  num problema balanceado de 100 classes (one-hundred plant species) e de 26
  (isolet); essas contagens de classes são conhecimento externo, do UCI. O
  artigo usou esses valores como estão: os R² e o erro publicados só se
  reproduzem com eles incluídos. Por isso mantive os valores sem alteração.
- **NaN**: nenhum. **Rótulos repetidos**: nenhum. Quatro pares têm features
  idênticas (`credit`, `japanese`, `thyroid_ann` e `thyroid_new_thyroid` contra
  as versões `_no_Nas`, com e sem imputação, seção 3.1). Caem no mesmo z; só
  `thyroid_ann` coincide também nos ER. Não há pares distintos a menos de 1e−6
  em nenhuma execução, e o jitter não seria necessário.
- **Empates no menor ER**: 27 instâncias (11 com 2 algoritmos, até uma com 6).
  O artigo não diz como desempata; o instancespace sorteia com semente
  (prelim.py:172-182).
- **β-hard**: 70 instâncias com ≥ 5 algoritmos ruins (64 se fossem > 5).

## PASSO 2: mapeamento de opções (instancespace 0.3.0)

Arquivos em `.venv-isa/lib/python3.12/site-packages/instancespace/`. Nome no
JSON entre parênteses quando é diferente do campo.

| opção do artigo | opção no instancespace (arquivo:linha) | (a) / (b) / (c) | equivalente? |
|---|---|---|---|
| minimizar ER | `perf.max_perf` (`MaxPerf`) data/options.py:164, 1255; ramo de minimização prelim.py:145-158 | false / false / false | sim |
| limiar absoluto | `perf.abs_perf` (`AbsPerf`) data/options.py:165, 1256; prelim.py:157 | true | sim |
| bom = ER ≤ 0.2 (Eq. 1) | `perf.epsilon` data/options.py:166; `y_bin = y <= epsilon` prelim.py:158, inclusivo como a Eq. 1 | 0.2 | sim |
| β = 0.5 | `perf.beta_threshold` (`betaThreshold`) data/options.py:167, 1257; `beta = good > β·n` prelim.py:196 | 0.55 (padrão) / 0.5 / 0.5 | sim; com 10 algoritmos 0.5 ≡ 0.55 (bom > 5 ⇔ bom > 5.5). Verificado: na etapa 01 só `run_options.json` muda |
| melhor = menor ER | não é opção: argmin prelim.py:155, empates sorteados prelim.py:172-182 | — | sim; o desempate não está no artigo |
| sem nova seleção (as 10 no PILOT) | `sifted.flag` data/options.py:297; sifted.py:584-596 (todas as features) | true (k=6 → 6 features) / false / false | sim. Com `k=10` e flag ligada, o filtro de correlação (rho=0.1) roda antes (sifted.py:611-646); preferi desligar |
| pré-processamento do artigo (√, atanh, N(0,1)) | não há. O PRELIM só oferece recorte por IQR (`bound.flag`, `prelim.iqrMultiplier`, prelim.py:689-714) e Box-Cox + z (`norm.flag`, prelim.py:724-847), ambos sob `auto.preproc` (data/options.py:193; prelim.py:903, 922) | Box-Cox / Box-Cox / desligado + `--preproc paper-mlc2018` | **não**; o engine aplica a transformação exata entre o PRELIM e o SIFTED (`run_stage(SiftedStage, x=..., y=...)`, instance_space.py:621-623) |
| PILOT numérico | `pilot.analytic` data/options.py:389; pilot.py:393 | false | sim (é o padrão) |
| BIPOP-CMA-ES, 10⁵ avaliações | não há: BFGS (`optim.fmin_bfgs`, pilot.py:1088) | — | **não** |
| 30 reinícios | `pilot.n_tries` (`ntries`) data/options.py:390, 1317; pilot.py:443 | 10 / 30 / 30 | sim (o número); verificado que aqui não muda nada (etapa 03) |
| escolha pela preservação topológica | não é opção: `pearsonr(pdist(x), pdist(z))` pilot.py:1098 e argmax pilot.py:1066 | — | sim, mesma definição |
| usesim = false | `trace.use_sim` (`usesim`) data/options.py:542, 1353; trace.py:439 | true / false / false | sim |
| π = 0.75 | `trace.purity` (`PI`) data/options.py:543, 1352; aplicada a cada triângulo do alpha shape trace.py:1325 | 0.55 / 0.75 / 0.75 | sim |
| δ = 1% da maior distância | não há: o TRACE legado usa DBSCAN com raio analítico (trace.py:1414-1441) | — | **não** |
| Δ = 25% da maior distância | não há: alpha shape com α = 2.15 fixo (trace.py:1314) | — | **não** |
| ρ = 10 (densidade mínima) | não há. `trace.min_instances` e `trace.min_area_frac` (data/options.py:546-547) são do TRACE3 e têm outra semântica | — | **não** |
| normalização pela envoltória convexa | o TRACE legado normaliza pelo footprint de todas as instâncias (trace.py:631); o TRACE3 usa ConvexHull (trace.py:750) | legado | **parcial**; o `compare_matilda.py` reporta as duas normalizações |
| Algoritmo 2 (contradições) | `trace.contra` data/options.py:545; diferença de polígonos por pureza trace.py:1147-1240 | true | parcial (outro algoritmo) |
| d = 2 | `pilot.dims` (padrão 2) | 2 | sim |
| (nosso) sem rotação, sem jitter | engine `--upstream-compat` | — | — |

Opções JSON de cada execução: `scripts/run_mlc2018.py` (`CONFIGS`).

## PASSO 3: execuções

| pasta | opções | features no PILOT |
|---|---|---|
| `runs/mlc_library_defaults/` | padrões da biblioteca; perf explícito (false, true, 0.2), que já é o padrão | 6 (SIFTED, k = 6) |
| `runs/mlc_paper_options/` | + betaThreshold 0.5, sifted.flag false, ntries 30, usesim false, PI 0.75; PRELIM automático | 10 |
| `runs/mlc_paper_faithful/` | (b) + auto.preproc false + `--preproc paper-mlc2018` | 10 |

Todas rodaram com `--upstream-compat` (sem rotação e sem jitter). O
instancespace **permite desligar o PRELIM automático** (`auto.preproc`); o que
continua rodando no PRELIM é só o cálculo de y_bin, β e melhor algoritmo sobre o
ER bruto, que é o que o artigo usa (Eq. 1). **Determinismo:** cada execução e
cada etapa da cadeia rodou duas vezes em processos separados, e todos os
arquivos saíram idênticos byte a byte (o `run_info.json` sem `generated_at` e
`timings_s`). As pontas da cadeia são idênticas a (b) e (c).

Cadeia "uma opção por vez" (`runs/mlc_ablation/`), de (a) até (c), e o que
muda em cada etapa:

| etapa | opção trocada | arquivos alterados |
|---|---|---|
| 01 | betaThreshold 0.55 → 0.5 | só `run_options.json` (**sem efeito**) |
| 02 | sifted.flag true → false | tudo a partir do SIFTED: projeção, PYTHIA, CLOISTER, footprints |
| 03 | ntries 10 → 30 | só `run_options.json` (**sem efeito**: o melhor dos 10 BFGS já é o melhor dos 30) |
| 04 | usesim true → false | só os footprints |
| 05 | PI 0.55 → 0.75 | só os footprints |
| 06 | PRELIM automático → `--preproc paper-mlc2018` | tudo a partir do PILOT; y_bin, β e portfolio não mudam |

## PASSO 4: comparação com o artigo

Saída completa: `scripts/compare_matilda.py --paper-only` (tabelas em Markdown
e `--json`).

### Projeção e PILOT

| grandeza | artigo | (a) defaults | (b) options | (c) faithful | veredito e causa |
|---|---|---|---|---|---|
| features no PILOT | 10 | 6 (faltam MCX, DNER, F4, N1) | 10 | 10 | (a) difere por `sifted.flag` (etapa 02) |
| A: Procrustes ortogonal, residual relativo | 0 | 0.796 | 0.175 | 0.437 | nenhuma coincide; veja a nota abaixo |
| A: rotação / reflexão | — | 32.7° / não | 157.8° / não | 11.3° / **sim** | — |
| A: residual com escala uniforme | 0 | 0.732 | 0.157 | 0.113 | — |
| A: residual com transformação linear 2×2 | 0 | 0.695 | 0.132 | **0.001** | (c) **coincide** a menos de M (valores singulares 0.769 / 0.605) |
| `trains` em [0.744, 2.833], mapeada pela transformação linear | — | [−0.08, 1.77] | [0.32, 2.09] | **[0.743, 2.834]** | (c) coincide |
| `trains` mapeada pelo Procrustes ortogonal | — | [−0.26, 2.02] | [0.22, 2.13] | [0.69, 3.94] | difere pela escala |
| vizinha mais próxima de `trains` (artigo: em [0.938, 2.281]) | heart_va_no_Nas | auto8 | lung_no_NAs | **heart_va_no_Nas** | (c) coincide; (b) difere pelo pré-processamento (etapa 06) |
| erro do PILOT (B, C por mínimos quadrados) | 1865.8 | 1754.8* | 1914.7* | **1865.73** | (c) coincide |
| preservação topológica | 0.8026 | 0.785* | 0.828* | 0.810 | (c) difere: outra M do mesmo ótimo; não isolável (otimizador sem equivalente) |
| R² (19 publicados), diferença máxima | 0 | 0.277 | 0.202 | **0.0005** | (c) coincide; (b) difere pelo pré-processamento (etapa 06); (a) também pelo SIFTED |
| mediana do R² (20) | 0.650 | 0.599 | 0.666 | **0.650** | (c) coincide |
| R² de N4 | não publicado | 0.621 | 0.540 | 0.515 | o Z do próprio artigo também dá 0.515 |

\* espaço de outra normalização (Box-Cox) ou com 6 features; o número não é
comparável ao do artigo.

Nota sobre o Procrustes. Pedi a comparação a menos de rotação e reflexão, mas o
PILOT só fixa o subespaço: trocar A por M·A e B por B·M⁻¹ não muda o erro para
nenhuma M invertível. Por isso R², erro e vizinhança do artigo podem coincidir
(e coincidem em c) enquanto o Procrustes ortogonal deixa 44% de residual: a M
entre (c) e o artigo tem escala ~1.3–1.65 e é anisotrópica. O residual menor de
(b) (0.175) é coincidência de escala, não fidelidade: o residual com
transformação linear de (b) é 0.132, contra 0.001 de (c). Entre as soluções do
mesmo ótimo, o critério do artigo (preservação topológica) não fixa a escala.
O BFGS do instancespace escolheu uma M com preservação 0.810, maior que a
0.8026 do artigo (o Z publicado dá 0.8025 nos nossos dados). Os 30 CMA-ES do
artigo não chegaram a ela. Isso não dá para testar aqui: não há CMA-ES no
instancespace, e o número de reinícios não muda nada (etapa 03).

**Checagem independente do ISA.** Com o pré-processamento da seção 6.1 e a A
publicada aplicados direto ao metadata, saem o erro 1865.7, a preservação
0.8025, os 19 R² com diferença ≤ 0.0006, `trains` em [0.745, 2.831] e
`heart_va_no_Nas` em [0.937, 2.281]. O metadata e o pré-processamento são os do
artigo (`tests/test_mlc2018.py`, testes rápidos).

### Medidas binárias

| grandeza | artigo | (a) | (b) | (c) | veredito |
|---|---|---|---|---|---|
| fração boa (ER ≤ 0.2): NB .596, LDA .630, QDA .357, CART .723, J48 .736, KNN .740, L-SVM .723, poly .532, RBF .728, RF .706 | não impresso | igual | igual | igual | coincide com a regra da Eq. 1 aplicada ao metadata (0 células diferentes) |
| β-hard | ≈20% da área; contagem não impressa | 70 | 70 | 70 | β 0.5 contra 0.55 sem efeito (etapa 01) |

### Footprints (Tabela 6)

Valores em % (área / densidade / pureza), normalizados pelo footprint de
espaço do TRACE, como o instancespace faz. "Z do artigo" é o TRACE do
instancespace aplicado ao Z publicado, com os rótulos e opções de (c): é a
coluna que separa o efeito do algoritmo de TRACE do efeito da projeção.

| footprint | Tabela 6 | (a) | (b) | (c) | Z do artigo |
|---|---|---|---|---|---|
| good NB | 43.5/115.0/97.4 | 60.7/101.4/100 | 50.5/102.7/86.4 | 59.6/92.4/83.5 | 49.7/106.2/86.0 |
| good LDA | 40.2/131.8/98.4 | 59.9/112.9/100 | 58.1/112.9/85.6 | 59.8/112.3/86.5 | 52.5/116.4/86.4 |
| good QDA | 8.5/238.3/97.9 | 13.4/134.3/100 | 18.1/85.8/84.8 | 21.6/105.2/84.4 | 16.4/135.9/81.2 |
| good CART | 57.6/114.5/98.7 | 68.3/107.2/100 | 58.6/103.1/97.7 | 66.3/104.4/95.6 | 59.2/102.5/96.2 |
| good J48 | 63.7/108.9/98.1 | 65.0/108.9/99.3 | 66.3/108.9/93.5 | 65.0/106.4/94.2 | 68.1/97.3/91.6 |
| good KNN | 62.4/109.2/98.1 | 66.3/106.8/100 | 60.7/112.7/95.9 | 64.0/100.2/97.6 | 57.2/110.1/97.8 |
| good L-SVM | 53.1/125.1/98.7 | 64.9/112.7/100 | 61.5/100.5/97.7 | 66.4/107.3/95.7 | 54.0/106.4/99.2 |
| good poly-SVM | 37.1/126.6/98.2 | 42.3/115.9/100 | 45.2/105.4/87.1 | 52.3/101.3/87.6 | 37.1/107.4/89.5 |
| good RBF-SVM | 55.5/126.6/96.9 | 69.1/107.1/100 | 63.4/113.0/95.4 | 65.1/98.5/98.4 | 54.3/114.2/97.8 |
| good RF | 50.4/129.0/95.4 | 66.0/110.8/100 | 63.8/109.4/91.2 | 67.3/111.1/89.9 | 64.3/107.2/90.6 |
| best: vazio/não vazio como no artigo (vazios no artigo: LDA, QDA, poly, RBF) | — | 4/10 | 8/10 | 7/10 | 8/10 |
| β-easy | 52.3/128.5/98.7 | 74.3/110.2/81.9 | 62.4/111.2/93.2 | 65.3/105.2/94.1 | 51.7/105.8/96.6 |
| β-hard | 19.7/140.2/90.6 | 17.8/153.2/76.3 | 14.5/126.5/87.2 | 22.8/106.1/89.6 | 18.9/102.9/83.3 |
| erro médio da área boa (pp) | — | 10.4 | 7.8 | 11.5 | **5.3** |
| Spearman da área boa | — | 0.81 | 0.77 | 0.59 | **0.85** |

**Veredito: os footprints não coincidem.** O que coincide qualitativamente:
QDA tem o menor footprint bom em todas as execuções, e QDA e poly-SVM não têm
footprint "best". Causas isoladas pela cadeia:

- `usesim` (etapa 04): com as previsões do PYTHIA, a pureza vai a 100% porque
  é medida contra os próprios rótulos previstos; com o desempenho observado ela
  cai para 79–94%.
- `PI` 0.75 (etapa 05): reduz as áreas boas; o erro médio cai de 11.7 para 7.8
  pp.
- pré-processamento e escala da projeção (etapa 06): o erro sobe de 7.8 para
  11.5 pp. A comparação com a coluna "Z do artigo" mostra que a escala/forma
  da M pesa. O mesmo subespaço com a M do artigo dá 5.3 pp, porque o TRACE do
  instancespace depende da escala: α = 2.15, simplificação 0.05 e buffer 0.01
  são absolutos. O Z de (c) tem área de envoltória 32.1, contra 14.9 no Z do
  artigo.
- o que sobra (5.3 pp, purezas de 81–99% contra 95–99%, densidade do QDA 136%
  contra 238%) vem do **algoritmo de TRACE**, sem equivalente (DBSCAN + alpha
  shape contra o Algoritmo 1 com δ, Δ e ρ), e da normalização. A normalização
  do artigo (11.6685 / 19.8827) não se reproduz: a envoltória convexa do Z
  publicado dá 14.925 / 15.75, e o footprint de espaço do instancespace sobre
  esse Z dá área 10.736.
- Uma reimplementação literal do Algoritmo 1 aplicada ao Z publicado também não
  dá a Tabela 6 (a área boa do QDA sai 37% contra 8.5%; as purezas ficam em
  75–95%). O texto do Apêndice B não basta para reconstruir o TRACE de 2018.
  Fiz isso só como diagnóstico, no scratchpad, e não versionei.

## PASSO 5: preparação para o MATILDA

`scripts/compare_matilda.py`:

- sem `output/`, imprime "MATILDA output not found ... nothing to compare yet"
  e sai com código 0 (verificado);
- com `output/`, compara estágio por estágio contra cada execução:
  - PRELIM: `algorithm_bin` por algoritmo, `beta_easy` e `portfolio`;
  - SIFTED: o conjunto de features;
  - PILOT: Procrustes ortogonal, com escala e linear, das coordenadas e da
    matriz; erro, preservação e R²;
  - CLOISTER: área, Hausdorff e IoU de `bounds` e `bounds_prunned` depois de
    alinhar;
  - PYTHIA: `svm_table` lado a lado e concordância de `algorithm_svm` e
    `portfolio_svm`;
  - TRACE: `footprint_performance` lado a lado e IoU dos polígonos, quando
    existirem;
- e compara a saída do MATILDA com o artigo, como as execuções.

Suposição registrada no código: o `portfolio_svm.csv` do MATLAB tem base 1
(0 = nenhum); o do instancespace tem base 0 (−1 = nenhum, `_serialisers.py:522-527`).
Conferir quando a saída chegar.

**O loader do app não abre uma pasta de saída do MATILDA.** Mesmo que o
MATILDA escreva todos os arquivos do `save_to_csv`, falta:

1. `run_info.json`: o app só lista pastas que o têm (loader_is.py:347), e o
   loader exige o arquivo (loader_is.py:531);
2. `run_options.json` (loader_is.py:532), com os nomes do instancespace: o
   loader lê `perf.max_perf` (loader_is.py:573) e `trace.purity`
   (loader_is.py:640); o `options.json` do MATILDA usa `MaxPerf` e `PI`;
3. `metadata.csv`, cópia da entrada com a coluna de instâncias
   (loader_is.py:587, 503);
4. os arquivos que só o engine escreve: `sifted_report.csv` (670),
   `pythia_proba.csv` (675), `pythia_confusion.csv` (682),
   `pythia_selection.csv` (687), `pilot_r2.csv` (692),
   `sifted_correlations.csv` (693) e `sifted_silhouette.csv` (695);
5. `portfolio_svm.csv` é lido com base 0 (loader_is.py:570); se o MATLAB grava
   com base 1, os nomes saem deslocados sem erro;
6. polígonos dos footprints no esquema Row/Part/Ring/Vertex/z_1/z_2
   (loader_is.py:405-410). Sem eles, todo footprint é lido como vazio
   (loader_is.py:656), mesmo com área em `footprint_performance.csv`.

Não implementei nada disso, como pedido.

## PASSO 6: testes e app

- `tests/test_mlc2018.py`: 11 testes (5 rápidos, 6 `slow`; ~35 s). Os rápidos
  verificam a projeção do próprio artigo sobre o metadata e a validação do modo
  `--preproc`. Os lentos rodam (c) e fixam o que foi encontrado:
  - os 19 R² com tolerância de 0.0015 e N4 = 0.515;
  - erro 1865.8 ± 0.2;
  - preservação 0.8099 ± 0.001 (> 0.8026);
  - residual linear < 0.005, Procrustes ortogonal 0.437 ± 0.01 com reflexão,
    escala 0.702;
  - `trains` e `heart_va_no_Nas`;
  - y_bin = Eq. 1 e 70 β-hard;
  - a tabela de footprints de `footprint_performance.csv` (±0.001), os
    footprints "best" vazios, β-hard e β-easy;
  - determinismo.
- Suíte completa (232 testes):
  - 188 não-e2e passaram;
  - dos 44 e2e, 42 passaram na rodada completa;
  - `test_lasso_shows_in_the_other_tabs[blood-transfusion-service-center]`
    falhou uma vez (status lido com 90 seleções, o laço chegou a 92) e passou
    ao rodar isolado (4/4); o teste é de interação e não passa pelo engine;
  - `test_upload_of_the_instancespace_example_runs_and_opens_the_tabs` deu erro
    porque eu rodei com `-p no:cacheprovider` (ele usa o cache do pytest) e
    passou com o cache ligado.
- App: abri as três execuções no servidor do app (Playwright), com a aba
  Instance Space colorida por "number of bad algorithms". Capturas em
  `runs/mlc_screenshots/` (fora do git): 235 pontos em cada, nenhum erro de
  JavaScript, "Features in PILOT: 6 of 10" em (a) e "10 of 10" em (b) e (c), e
  a regra "good = algo_* <= 0.2". Em (c), `trains` é o ponto escuro isolado
  embaixo, em (−0.10, −4.00): a reflexão em relação ao artigo que o Procrustes
  encontrou.
