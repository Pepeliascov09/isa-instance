# Validação do engine contra a análise de regressão do MATILDA

<p class="small">Branch <code>matilda-validation</code>, 30/10/2026. Referência: página "Footprint Analysis / Regression" do MATILDA, o seu <code>instancespace-data.zip</code> (MATLAB, <code>model.mat</code> de 04/06/2020) e o código MATLAB do repositório <code>andremun/InstanceSpace</code>. Engine: instancespace 0.3.0, modo <code>--upstream-compat</code> (sem rotação padronizada, sem jitter).</p>

## 1. O que a página usou (verificado no zip)

- **Instâncias:** 4.855 das 7.693 de `metadata_matilda.csv`, escolhidas por um arquivo de índices (`selvars.fileidx`) que não vem no zip. As 4.855 estão no CSV com os mesmos identificadores, na mesma ordem e com os mesmos valores; o critério da escolha não está documentado.
- **Algoritmos e features:** 8 dos 14 algoritmos e 7 das 34 features, fixados à mão. "Avg. Performance" é a média do NMAE bruto dessas instâncias; as médias, os desvios e o Oracle batem exatamente. Menor é melhor.
- **"Good":** relativo, `NMAE/melhor − 1 ≤ 0,05`, a única definição que reproduz as 8 porcentagens.

## 2. O código MATLAB da execução

O `model.mat` não traz versão, só a data de criação: 04/06/2020, 01:40 (Windows). Três indícios apontam para o commit **`ff71af7`** (19/05/2020):

- as opções e os campos do modelo têm o formato dessa época;
- as footprints da página têm pureza abaixo do PI. Isso só é possível depois do `ff71af7`, que comentou o teste de pureza (no `3298cd2`, uma footprint com pureza 0,476 seria descartada);
- `model.pythia` não tem `mu` nem `sigma`, campos que o `371c679` (11/06/2020) acrescentou.

*Ressalva:* a execução pode ter usado alterações locais não commitadas. Nessa versão não existe `PRELIM.m`; o pré-processamento fica em `trainIS.m` e `autoNormalize.m`.

| pergunta | o que o código faz | explica a divergência do TRACE nas coordenadas do MATILDA? |
|---|---|---|
| (a) Box-Cox no Y bruto? | **Sim.** O relativo só define o "good" (`trainIS.m:139`); Y fica bruto e vai ao `autoNormalize` (`trainIS.m:186`): zeros → eps (`autoNormalize.m:19`), `boxcox` e `zscore` (`:26-27`). Normalização antes do subconjunto (`trainIS.m:175-237`) | não é TRACE; explica o PILOT (seção 3) |
| (b) PI, RHO, PCTILE | **Não entram.** O único uso está comentado (`TRACE.m:249-254`); PCTILE não aparece em nenhum `.m` do commit | **em parte:** sem poda por pureza, a "good" de grad_boost fica com pureza 0,476. No instancespace com pureza 0 ela vai a 0,70 (MATILDA: 0,77). Não explica o adaboost |
| (c) área normalizada | área / área da footprint do **espaço inteiro**, construída pelo mesmo `TRACEbuild` (`TRACE.m:22`, `:262-266`): DBSCAN (nn até 100, `:115`) e `boundary(P, 1)` (`:120`) | **em parte:** o espaço do MATLAB tem área 19,73 (4.774 instâncias dentro); o do instancespace, nas mesmas coordenadas, 23,34. Só esse denominador leva a "good" de grad_boost (pureza 0) de 0,70 para 0,82 |
| (d) recorte por outras footprints | **Sim.** As "best" se cortam duas a duas (`TRACE.m:48-59`) e a "good" de cada algoritmo é cortada pela "bad" do **mesmo** algoritmo (`:60-63`); quem tem menor pureza na interseção perde a área e é reajustado (`TRACEtight`, `:210-236`). O instancespace não constrói footprints "bad" | **adaboost, sim:** a "good", com pureza 0,15, perde a interseção para a "bad". Lendo o `TRACE.m` em Python, a área normalizada dá **0,005**, igual à da página. **grad_boost, não:** a mesma regra o leva a 0,007, mas nas saídas do MATILDA a "good" e a "bad" do grad_boost se sobrepõem em 15,19 (77% do espaço). Ou seja, a página não removeu essa contradição como o código manda; a causa está em aberto |

A releitura em Python (`scripts/trace_matlab2020.py`) aproxima o `boundary` do MATLAB por um alpha shape de região única e ignora o `rmslivers`; reproduz só a área "good" do adaboost (densidade 2,25 contra 1,95, pureza 0,78 contra 0,625; espaço 23,3 contra 19,7). O PYTHIA de 2020 usa `fitcsvm(..., 'OptimizeHyperparameters', 'auto')` em 20 avaliações (`PYTHIA.m:44-53`); que C = 0,001 seja o limite inferior do intervalo padrão do MATLAB vem da documentação, não verifiquei.

## 3. Mudanças no engine

- **Bug do `fileidx` (corrigido no engine):** o PRELIM do instancespace devolve os rótulos do subconjunto como `PrelimOutput.instlabels`, mas `Model.data.inst_labels` continua com todos os rótulos, e o `save_to_csv` quebra. O engine agora troca os rótulos (e as fontes) pelos do PRELIM antes de gravar e registra isso em `run_info.json["instance_subset"]`. O teste novo (`tests/test_fileidx.py`, iris com 100 de 150 linhas, nos dois modos) falhou antes da correção, com o erro original, e passa depois. O instancespace não foi alterado.
- **Testes de navegador:** 44 e2e passam (o lasso instável do blood-transfusion não falhou nesta rodada); a caixa do Box-Cox aparece legível nas opções avançadas.
- **Opção `--raw-perf-boxcox`** (desligada por padrão; caixa "Box-Cox of the raw performance" nas opções avançadas da interface): aplica o Box-Cox ao desempenho bruto, como o MATLAB de 2020; vai para `run_info.json["perf_boxcox"]` e `docs/output_format.md`. Nas 4.855 instâncias, os λ saem iguais aos do `model.mat` e o `algorithm_process.csv` bate com o do MATILDA a **6,1·10⁻¹⁴**; "good", beta e melhor algoritmo não mudam. Tempos: PILOT 37 s, PYTHIA 471 s, TRACE 17 s, total 525 s.

## 4. Comparação estágio por estágio (com `--raw-perf-boxcox`)

| estágio | resultado |
|---|---|
| PRELIM, SIFTED | "good" e beta 100% iguais; melhor algoritmo em 99,8% (as 9 diferenças são empates, que o MATLAB sorteia: `trainIS.m:160-168`); as mesmas 7 features |
| PILOT | **bate a menos de mapa linear:** resíduo relativo de 0,0002 nas coordenadas (0,22 com alinhamento ortogonal; valores singulares 1,33 e 1,24); o mesmo erro do PILOT (23.600,02); R² a 10⁻⁴. Sem a opção, o resíduo linear era 0,17 |
| CLOISTER | depois de rotação e escala, a fronteira coincide com a da página (interseção sobre união 0,945) |
| PYTHIA | acurácia a até 3 pontos e precisão a até 5 (fora o linear_svr); seletor com 77% de precisão (MATILDA: 64%); C bem diferente (MATILDA usa 0,001–0,002 em 6 de 8 SVMs, o nosso 0,1–2,7) |
| TRACE | continua muito diferente (grad_boost "good": 0,006 contra 0,773): a causa está no TRACE (seção 2), não na projeção |

<img src="ours_vs_matilda_rawy.png" style="width:46%" alt="Projeções do MATILDA e do nosso engine com Y bruto">

## 5. linear_svr

A média 1,615 vem dos dados (sem as 48 piores instâncias, 1%, cai para 0,97). No MATILDA o SVM do linear_svr (C = 0,002) não prevê nenhuma instância "good", embora haja sinal no espaço (AUC 0,71 com kNN); no nosso engine (C = 0,44) ele prevê, mas o seletor, que fica com o algoritmo previsto "good" de maior precisão, também nunca o escolhe.

## 6. Escala do TRACE: diagnóstico e a opção `--invariant-trace`

O TRACE do instancespace usa distâncias absolutas, então transformações de determinante 1 (que preservam qualquer área) mudam as footprints em até 0,14 de área normalizada. Normalizar a nuvem antes (centralizar, covariância identidade, orientação padronizada) zera isso para esticamentos e cisalhamentos, mas sobravam variações de até 0,17 sob rotação de 90° e 0,18 sob espelho. **Diagnóstico (verificado, nas coordenadas normalizadas):**

- **H1, raio do DBSCAN pela amplitude dos eixos: não explica.** Para 90° e espelhos o raio nem muda (0,22022 nos dois casos); fixando o raio no valor da nuvem original a variação continua idêntica. Só entra em ângulos genéricos (37°: raio 11% maior).
- **H2, ordem das linhas: não explica.** Três permutações dão diferença exatamente 0 (o TRACE ordena os pontos com `np.unique`).
- **Etapa responsável: o início do anel do alpha shape.** Testando cada etapa na métrica da nuvem original: só o alpha shape zera a variação de 90° e espelho; todas as outras juntas, sem ele, deixam a variação inteira. O alpha shape é geometricamente igual (`equals`), mas o anel começa em outro vértice; o `simplify` (Douglas-Peucker) fixa o primeiro vértice e simplifica diferente já na footprint do espaço (13,7247 vs 13,7242), e a poda por pureza e a remoção de contradições amplificam até 0,17. Canonicalizar o anel (anti-horário, início no vértice mais distante do centroide) antes do `simplify` zera a diferença nas três isometrias.

**A opção** (desligada por padrão; caixa "Invariant TRACE" na interface; `run_info.json["invariant_trace"]`; `docs/output_format.md`): o z do TRACE é centralizado e branqueado, orientado, com a **reflexão fixada** pelo sinal da assimetria da coordenada ao longo da diagonal de 45° (ímpar sob o espelho pela reta de 135°, que mantém o centroide "ruim"; espelha-se quando é positiva; |assimetria| ≤ 10⁻¹² é empate: sem espelho, registrado; nos cinco conjuntos testados ela fica a 2–4,5 erros-padrão de zero) e arredondado a 8 decimais, para que o ruído de 10⁻¹⁵ do mapa não chegue às contagens discretas de pontos em polígonos (sem isso, uma footprint "best" do iris aparecia num mapa e não noutro). O TRACE roda com o raio do DBSCAN pela **caixa envolvente de área mínima** (a mesma fórmula no ângulo que a minimiza: invariante; na configuração atual muda o raio −1,8% no espaço e −5% a −14% nas "good", contra −15% a −25% do casco convexo) e com anéis canônicos antes de `simplify` e `triangulate`. O TRACE original ainda roda (o `run_stage` da biblioteca não aceita subclasse) e tem a saída substituída; o z vai para `coordinates_trace.csv`, sobre o qual a interface desenha as footprints.

**Resultado (`scripts/trace_invariant.py`, 7.693 instâncias, matriz da página):** sob diag(2, ½), diag(4, ¼), cisalhamento, rotações de 30°, 90° e 180°, espelho e três composições, a configuração atual muda a área normalizada em até 0,14 e a pureza em até 1,0; **com a opção, a diferença é exatamente 0 nas 11 transformações** (área, densidade e pureza), com a reflexão aplicada só nos três mapas que contêm espelho. Em relação à configuração atual, as áreas "good" mudam 0,05 em média e até 0,11 (grad_boost: 0,558 → 0,449), porque o quadro branqueado é outro quadro. Testes: `tests/test_invariant_trace.py` (no iris, sem a opção o TRACE muda sob cada um dos 8 tipos de mapa; com ela, igual a 10⁻⁹).

<img src="trace_invariant.png" style="width:88%" alt="Footprint good de grad_boost sob quatro transformações, sem e com --invariant-trace">

## 7. Features com IQR zero

n5, n7, n8, n9 e t3 viram NaN no PRELIM e são descartadas em silêncio no SIFTED. O engine não quebra no caminho padrão; com `sifted.flag = False`, o PILOT devolve coordenadas NaN.
