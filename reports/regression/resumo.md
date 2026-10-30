# Validação do engine contra a análise de regressão do MATILDA

<p class="small">Branch <code>matilda-validation</code>, 30/10/2026. Referência: página "Footprint Analysis / Regression" do MATILDA e o seu <code>instancespace-data.zip</code> (MATLAB, <code>model.mat</code> de 04/06/2020). Engine: instancespace 0.3.0, modo <code>--upstream-compat</code> (sem rotação padronizada, sem jitter).</p>

## 1. O que a página usou (verificado no zip)

- **Instâncias:** 4.855 das 7.693 de `metadata_matilda.csv`, escolhidas por um arquivo de índices (`selvars.fileidx`) que não vem no zip; refizemos a lista a partir de `model.data.instlabels`. As 4.855 estão no CSV com os mesmos identificadores, na mesma ordem e com os mesmos valores. Ficaram de fora 2.838 (M3C 2.700, EvolvedBlackBox 120, BlackBoxData 18), entre elas as 102 com NMAE ≥ 10³. O critério da escolha não está documentado.
- **Algoritmos e features:** 8 dos 14 algoritmos e 7 das 34 features, fixados à mão (`selvars.algos`, `selvars.feats`).
- **Métrica:** "Avg. Performance" é a média do NMAE bruto nessas 4.855 instâncias. As 8 médias, os 8 desvios e o Oracle (0,118 / 0,281) batem exatamente. Menor é melhor.
- **"Good":** relativo, `NMAE/melhor − 1 ≤ 0,05`. Entre todos os limiares relativos (0 a 2, passo 10⁻⁴) e absolutos, é a única definição que reproduz as 8 porcentagens; reproduz também `algorithm_bin.csv` célula a célula.

## 2. Execução com as opções da página

`scripts/run_regression_matilda.py` → `runs/regression_matilda_compat/`. Iguais às do `model.mat`: perf (MaxPerf 0, AbsPerf 0, ε 0,05, β 0,55), preproc/bound/norm, selvars (algos, feats, fileidx), PILOT numérico com 30 tentativas, CLOISTER (0,05 / 0,7), PYTHIA (5 dobras, sem pesos), TRACE (usesim 0, PI 0,75). Mapeada: `clust.flag 0` → `sifted.k = 7` (com k ≥ nº de features o SIFTED pula o agrupamento). Sem equivalente no instancespace: `trace.RHO`, `trace.PCTILE`, `diversity`, `corr.threshold` e a grade do PYTHIA (`cvgrid`); para a grade foi usado o ajuste padrão (sobol, 20 iterações). Como no instancespace, o MATLAB calcula os limites e a normalização do PRELIM nas 7.693 instâncias e só depois toma o subconjunto (verificado: a mediana de n1 guardada é 121, a do conjunto completo).

**Tempos** (4.855 instâncias): PRELIM 0,29 s · SIFTED 0,008 s · PILOT 118 s · PYTHIA 530 s · CLOISTER 0,006 s · TRACE 10,8 s · total 658 s.

**Bug do instancespace 0.3.0 com `fileidx`:** todos os estágios rodam, mas `save_to_csv` quebra porque `model.data.inst_labels` fica com 7.693 rótulos para matrizes de 4.855 linhas (reproduzido no iris). O script contorna isso trocando só os rótulos antes de gravar; biblioteca e engine não foram alterados.

## 3. Comparação estágio por estágio

| estágio | resultado | causa |
|---|---|---|
| PRELIM | "good" e beta-easy iguais em 100%; melhor algoritmo em 99,8% | as 9 divergências são todas empates |
| SIFTED | as mesmas 7 features | — |
| PILOT | não bate nem a menos de mapa linear: resíduo relativo 0,51 com alinhamento ortogonal e 0,17 com mapa linear (nas coordenadas) | **verificado:** o X pré-processado é igual, o Y não. O MATLAB de 2020 aplica Box-Cox ao **NMAE bruto** (reproduz o `algorithm_process.csv` dele com erro de 6·10⁻¹⁴); o instancespace aplica ao **desempenho relativo**. Com as entradas do MATILDA, o PILOT do instancespace chega ao mesmo erro (23.600,02) e à mesma matriz a menos de mapa linear (resíduo 0,0013; com alinhamento ortogonal, 0,22) |
| CLOISTER | visual (figura): depois do mapa linear, a fronteira tem a forma da página | segue do PILOT |
| PYTHIA | acurácias a ±4 pontos; precisão, recall e hiperparâmetros diferentes | coordenadas diferentes e outro método de ajuste; o MATLAB escolhe C = 0,001–0,002 em 6 de 8 SVMs |
| TRACE | footprints muito diferentes | **verificado:** a diferença continua com as coordenadas e os rótulos do próprio MATILDA, logo é do algoritmo do TRACE, não do PILOT |

| área normalizada | good: MATILDA | nosso | nosso TRACE nas coords. do MATILDA | best: MATILDA | nosso | nosso nas coords. do MATILDA |
|---|---|---|---|---|---|---|
| bayesian_ARD | 0,377 | 0,273 | 0,227 | 0,349 | 0,158 | 0,189 |
| grad_boost | 0,773 | 0 | 0,005 | 0,561 | 0 | 0,001 |
| random_forest | 0,027 | 0,009 | 0,010 | 0,018 | 0 | 0,003 |
| outros 5 | 0,003–0,020 | 0–0,011 | 0–0,016 | 0–0,067 | 0 | 0–0,004 |

Várias footprints do MATILDA têm pureza abaixo do PI de 0,75; a de grad_boost ("good") cobre 4.464 das 4.855 instâncias com pureza 0,476. O instancespace corta os triângulos com pureza abaixo de 0,75. **Verificado:** é esse corte que encolhe as nossas footprints (com pureza 0, a de grad_boost vai a 0,70). Mas nenhum limiar reproduz todas: com pureza 0, a de adaboost vai a 0,55, contra 0,005 no MATILDA. *Hipótese:* o TRACE de 2020 usa o PI de outra forma, junto com RHO e PCTILE; sem o código MATLAB não dá para conferir.

| PYTHIA (MATILDA / nosso) | precisão % | recall % | C |
|---|---|---|---|
| bayesian_ARD | 67,4 / 73,0 | 40,9 / 54,4 | 917 / 8,2 |
| grad_boost | 61,3 / 64,8 | 65,7 / 69,7 | 188 / 1,2 |
| linear_svr | — / 61,1 | 0,0 / 5,4 | 0,002 / 8,1 |
| seletor | 63,5 / 69,6 | 39,6 / 49,2 | |

<img src="ours_vs_matilda.png" style="width:72%" alt="Projeções do MATILDA e do nosso engine, com as fronteiras do CLOISTER">

## 4. linear_svr: média 1,615, desvio 8,267, nunca selecionado

- **A média e o desvio vêm dos dados.** Mediana 0,101, percentil 99 em 30,6, máximo 229. Sem as 48 piores instâncias (1%), a média cai para 0,97 e o desvio para 3,19. Nelas, o linear_svr erra 44 vezes mais que a mediana dos outros algoritmos.
- **No MATILDA, o SVM do linear_svr não prevê nenhuma instância como "good".** Refeito em validação cruzada sobre as coordenadas do MATILDA, com C = 0,002, a acurácia de 87,4% é exatamente a proporção de "bad". Mas há sinal: um kNN separa as instâncias "good" com AUC 0,71, como para o nu_svr (os demais ficam entre 0,73 e 0,84). *Hipótese:* um ajuste por acurácia, com classes desbalanceadas e sem pesos, levou ao C mínimo.
- **Com um SVM melhor, ele ainda perde a seleção.** Na nossa execução, com C = 8,1, o SVM prevê instâncias "good" (precisão 61%), mas o seletor continua sem escolher o linear_svr. O seletor fica, em cada instância, com o algoritmo de maior precisão entre os previstos como "good", e cinco dos outros sete têm precisão maior. O nu_svr, nunca escolhido no MATILDA, passa a ser escolhido em 250 instâncias.

## 5. A escala do TRACE

O TRACE legado do instancespace trabalha em unidades absolutas em cinco etapas:

- o raio do DBSCAN, tirado do produto das amplitudes dos eixos, e a distância comparada com ele;
- o alpha shape, que descarta os triângulos com circunraio ≥ 1/2,15;
- a simplificação, com tolerância 0,05;
- a triangulação da poda por pureza;
- a suavização, com `buffer(0,01)`.

**Ilustração com a matriz da página** (não reproduz o MATILDA): 7.693 instâncias, nosso PRELIM, "good" pelo padrão do instancespace (NMAE ≤ 0,2), pureza 0,55. Sob `diag(s, 1/s)` (s = 2, 4) e sob um cisalhamento, todos de determinante 1, a área de qualquer região fixa é a mesma, mas as footprints mudam:

- a área normalizada "good" varia até 0,14 (adaboost: 0,49 → 0,35);
- a pureza varia até 0,16;
- três footprints "best" aparecem ou somem.

**Causa confirmada:**

- **Escala uniforme** `diag(c, c)`: multiplicar o raio do alpha shape, a tolerância e o buffer por c elimina a variação exatamente.
- **Determinante 1:** nenhum fator corrige parâmetros isotrópicos. A variação só some (diferença 0) quando as cinco etapas medem distâncias na métrica do espaço original; corrigir uma etapa de cada vez não basta (resta de 0,09 a 0,14).

Como o PILOT só fixa a projeção a menos de um mapa linear, **áreas, densidades e purezas de duas execuções só são comparáveis se as projeções estiverem na mesma escala e forma.**

<img src="trace_scale.png" style="width:80%" alt="Mesma nuvem em três transformações de determinante 1 com a footprint good de grad_boost">

## 6. Features com IQR zero (n5, n7, n8, n9, t3)

Nessas cinco features, de 82% a 99% dos valores são iguais à mediana, então o limite mediana ± 5·IQR torna cada coluna constante e o Box-Cox/z-score dá NaN. Nenhuma está entre as 7 da página.

- **Engine no metadata completo com as opções padrão: não quebra.** O SIFTED zera a correlação NaN e descarta as cinco como `dropped_correlation`, sem aviso do instancespace.
- **Fora desse caminho, quebraria:** com `sifted.flag = False`, o PILOT devolve coordenadas NaN sem erro; com o filtro de densidade, o `cKDTree` lança erro.
- Nada foi corrigido.
