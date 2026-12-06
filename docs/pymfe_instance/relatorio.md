# Meta-features do PyMFE em nível de instância — mapeamento e protótipo

Natan Pepeliascov, IC7 (FAPESP), orientação Profa. Ana Carolina Lorena (ITA).
Tarefa pedida por e-mail em 02/12/2026; apresentação na Reunião IC de
11/12/2026, 14h. Repositório `isa-instance`, branch `matilda-validation`.

Tudo aqui é em **nível de observação**: cada linha é uma instância do
dataset. A ISA em nível de dataset (IC8, Bernardo) não entra.

Referência de ISA usada: o artigo que está no repositório,
`reference/matilda/ml_classification/paper.pdf`, citado em
`paper_reference.json` como Muñoz, Villanova, Baatar & Smith-Miles (2018),
*Instance spaces for machine learning classification*, Machine Learning. Eu
não tive acesso ao anexo do e-mail; se o anexo for outro artigo, a
referência deve ser trocada.

## 0. Ambiente e verificações iniciais

| Item | Valor verificado |
|---|---|
| Ambiente | `.venv` (Python 3.11.9): **PyMFE 0.4.4**, PyHard 2.2.4, scikit-learn 1.5.2, python-igraph 1.0.0. O `.venv-isa` (3.12) não tem PyMFE nem PyHard. |
| PyMFE 0.4.4 | **112 medidas em 11 grupos**: general 11, statistical 29, info-theory 8, model-based 14, landmarking 7, relative 7, clustering 8, complexity 22, itemset 2, concept 4 (`MFE.valid_metafeatures(groups=[g])`). |
| OpenML 458 | `analcatdata_authorship` v1, carregado com `fetch_openml(data_id=458)`: **841 instâncias, 70 atributos inteiros, 4 classes** (Austen 317, London 296, Shakespeare 173, Milton 55). Confere com o que foi apurado. Na máquina foi preciso `SSL_CERT_FILE=$(.venv/bin/python -m certifi)` para o download. |
| BookID | **Não é um identificador global de livro**: tem 12 valores e é uma numeração *dentro* de cada autor. A tabela cruzada BookID × Author mostra 7 dos 12 valores com mais de uma classe (ex.: BookID 1 tem 45 Austen, 51 London, 46 Milton, 13 Shakespeare); só BookID 8–12 são exclusivos de Shakespeare. Então vaza a classe **parcialmente** (BookID ≥ 8 ⇒ Shakespeare; Milton só em 1 e 2), não totalmente. Foi **excluído** das features em todo o protótipo (69 atributos restantes), porque não é uma contagem de palavra e carrega informação de rótulo. Registrado como dúvida (seção 6). |
| Dataset é muito fácil | Com o portfólio da IC7 (kNN, árvore, NB, logreg, SVM RBF, RF; 5 folds): acurácias 0,94–0,996; **779 de 841 instâncias com `n_wrong = 0`** e só 9 com `n_wrong ≥ 2`; mediana de `ih` 0,021. Isso limita o que as correlações com dificuldade dizem (seção 4). |

Fontes das definições: código do PyMFE 0.4.4 e do PyHard 2.2.4 instalados
(docstrings e implementação), não a documentação on-line.

## 1. Classificação das medidas por grupo

Classes: **(a)** computável por instância (a medida do dataset já é um
resumo de um valor por instância, ou o valor por instância é imediato);
**(b)** adaptável, com a definição explícita de como; **(c)** só em nível de
dataset. A coluna "protótipo" dá o nome da coluna em
`isaspace/instance_mfe.py` quando foi implementada.

### 1.1 Complexity (22) — só o que o PyHard 2.2.4 não cobre

O PyHard já calcula por instância kDN, DS, DCP, TD_P, TD_U, CL, CLD, MV, CB,
N1, N2, LSC, LSR, Harmfulness, Usefulness e os que ele chama de F1–F4.
Atenção aos nomes: o **F1 do PyHard** é a fração de atributos em que a
instância cai na região de sobreposição das classes, que no PyMFE é o
**F2** ("volume of the overlapping region"); o F2–F4 do PyHard são o
min/média/max por instância de uma medida de distância ao centro da região
de sobreposição (`do_t`), que não corresponde ao F1 (razão de Fisher) nem ao
F3/F4 (eficiência de atributo) do PyMFE.

| Medida PyMFE | Classe | Como / por quê | PyHard | Protótipo |
|---|---|---|---|---|
| f1 (razão de Fisher máxima) | (b) | projeção no atributo de maior razão de Fisher: distância do valor da instância à média da própria classe sobre a distância à média da outra, por par de classes | não (o "F1" do PyHard é outra coisa) | — |
| f1v (Fisher direcional) | (b) | idem, na direção de Fisher (LDA): é o `st_lda_margin` abaixo | não | `st_lda_margin` |
| f2 (volume de sobreposição) | (a) | fração dos atributos em que o valor da instância está no intervalo de sobreposição das classes | **sim: é o F1 do PyHard** (Spearman 1,000 no 458) | `cx_f2_overlap_frac` (duplicado, mantido só para documentar) |
| f3, f4 (eficiência de atributo) | (b) | 0/1: a instância está fora da região de sobreposição do atributo mais eficiente (f3) / de algum atributo da sequência (f4) | não com essa definição (o F3/F4 do PyHard vêm de `do_t`) | — |
| l1, l2 (SVM linear: soma de erros, taxa de erro) | (a) | perda hinge e acerto *out-of-fold* da instância num SVM linear | não (não há modelo linear no PyHard) | `cx_l1_hinge`, `cx_l2_correct` |
| l3 (não-linearidade do linear) | (b) | erro do SVM linear em pontos sintéticos interpolados a partir da instância e de um vizinho da mesma classe | não | — |
| n1 | — | — | sim (N1) | — |
| n2 | — | — | sim (N2) | — |
| n3 (erro do 1-NN) | (a) | erro leave-one-out do 1-NN da instância | parcial: kDN usa k = 5 (fração de vizinhos discordantes), não o 1-NN | `cx_n3_loo` |
| n4 (não-linearidade do k-NN) | (b) | como l3, com 1-NN | não | — |
| t1 (hiperesferas) | (a) | raio da hiperesfera centrada na instância até o inimigo mais próximo | redundante com LSR (mesmo raio normalizado) | — |
| t2, t3, t4 (dimensionalidade) | (c) | são razões n/d e d_PCA/d do dataset; não há versão por instância que não seja constante | — | — |
| lsc | — | — | sim (LSC) | — |
| c1, c2 (desbalanceamento) | (a) | frequência da classe da instância | sim (CB e MV) | `it_class_surprisal` (Spearman 1,0 com MV) |
| density (densidade do grafo) | (a) | grau da instância no grafo ε-NN de mesma classe | não | `cx_degree` |
| cls_coef (coef. de agrupamento) | (a) | coeficiente de agrupamento local da instância | não | `cx_local_cls_coef` |
| hubs | (a) | o PyMFE já devolve um *hub score* por instância e depois resume | não | `cx_hubs` |

### 1.2 Statistical (29)

| Medida | Classe | Como / por quê | Protótipo |
|---|---|---|---|
| mean, median, min, max, range, sd, var, iq_range, mad, t_mean, g_mean, h_mean | (b) | são posições/escalas por atributo; por instância vira **quão longe do centro do atributo a instância está**: \|z-score\| médio e máximo sobre os atributos | `st_z_mean_abs`, `st_z_max_abs` |
| skewness, kurtosis | (b) | influência jackknife: \|estatística(todos) − estatística(sem a instância)\|, média sobre os atributos | `st_skew_influence`, `st_kurt_influence` |
| cov, cor, eigenvalues, nr_cor_attr | (b) | a estrutura de covariância é do dataset; por instância: distância de Mahalanobis à média global e erro de reconstrução pela PCA que explica 95 % da variância (quanto da instância fica fora dos eixos principais) | `st_mahalanobis`, `st_pca_recon_error` |
| nr_outliers | (a) | número de atributos em que o valor da instância sai dos bigodes de Tukey | `st_n_outlier_attrs` |
| sparsity | (b) | frequência relativa média dos valores da instância nas suas colunas (valores raros ⇒ baixa) | `st_value_commonness` |
| gravity (distância entre centros das classes) | (b) | distância ao centróide da própria classe, ao centróide mais próximo de outra classe e a razão entre elas | `st_dist_own_centroid`, `st_dist_other_centroid`, `st_centroid_ratio` |
| can_cor, nr_disc, w_lambda, p_trace, lh_trace, roy_root, sd_ratio | (b) | são estatísticas de separabilidade multivariada (LDA/MANOVA); por instância: margem na projeção LDA (distância ao centróide de outra classe menos ao da própria) | `st_lda_margin` (as cinco estatísticas colapsam numa só adaptação) |
| nr_norm | (c) | teste de normalidade por atributo; a contribuição de uma instância ao p-valor de Shapiro não tem interpretação útil | — |

### 1.3 Info-theory (8)

Os atributos numéricos são discretizados (o PyMFE faz isso antes do grupo);
no protótipo, 5 bins de igual frequência por atributo.

| Medida | Classe | Como / por quê | Protótipo |
|---|---|---|---|
| attr_ent | (a) | a entropia é a média de −log2 p(valor); por instância: surpresa média dos seus valores | `it_attr_surprisal_mean` |
| class_ent | (a) | −log2 p(classe da instância) | `it_class_surprisal` (= MV/CB do PyHard em ordem) |
| joint_ent | (a) | −log2 p(bin, classe), média sobre os atributos | `it_joint_surprisal_mean` |
| mut_inf | (a) | informação mútua pontual log2 p(bin,classe)/(p(bin)p(classe)), média e mínimo sobre os atributos: PMI negativa ⇒ o valor é mais típico de outra classe | `it_pmi_mean`, `it_pmi_min` |
| class_conc, attr_conc (coef. de concentração) | (b) | contribuição da célula (bin da instância, classe) à estatística de concentração; não implementado | — |
| eq_num_attr, ns_ratio | (c) | razões entre entropias do dataset (número equivalente de atributos, ruído); versão por instância seria (surpresa − PMI)/PMI, sem interpretação clara | — |

### 1.4 Model-based (14) — árvore de decisão

A medida do dataset descreve a árvore; por instância, descreve **a folha em
que a instância cai**. No protótipo a árvore é ajustada *out-of-fold*
(10 folds) para que a folha não seja a que foi construída com a própria
instância.

| Medida | Classe | Como / por quê | Protótipo |
|---|---|---|---|
| tree_depth, leaves_branch | (a) | profundidade da folha da instância | `mb_leaf_depth` |
| leaves_corrob | (a) | fração das instâncias de treino na folha | `mb_leaf_size_frac` |
| leaves_homo, tree_shape, tree_imbalance | (b) | forma da subárvore que contém a folha; implementado só a impureza (Gini) da folha | `mb_leaf_impurity` (constante 0: a árvore completa tem folhas puras; ver 3.2) |
| var_importance | (b) | soma das importâncias dos atributos testados no caminho da instância | `mb_path_importance` |
| leaves_per_class | (b) | fração das folhas da classe da instância; é função só da classe | — |
| leaves, nodes, nodes_per_attr, nodes_per_inst, nodes_per_level, nodes_repeated | (c) | contagens globais da árvore | — |
| (extra) acerto da folha | (a) | a classe majoritária da folha é a da instância? | `mb_tree_correct` |

Diferença para o PyHard: TD_U/TD_P são a profundidade da folha numa árvore
ajustada **com** a instância (in-sample), DS/DCP o tamanho e a pureza do
disjunto da árvore podada. Aqui a folha é *out-of-fold*; no 458 a correlação
`mb_leaf_depth` × TD_U é só 0,29 e `mb_leaf_size_frac` × DS é 0,83.

### 1.5 Landmarking (7) e Relative (7)

O PyMFE reporta a acurácia por fold de sete modelos simples. Por instância:
**acerto (0/1) e probabilidade da classe verdadeira, out-of-fold (10
folds)** de cada landmarker. Todos (a).

| Medida | Modelo (como no PyMFE) | Protótipo |
|---|---|---|
| best_node | toco de decisão no atributo mais importante (importância de árvore nos folds de treino) | `lm_best_node_correct`, `lm_best_node_ptrue` |
| random_node | toco num atributo aleatório | `lm_random_node_*` |
| worst_node | toco no atributo menos importante | `lm_worst_node_*` |
| linear_discr | LDA | `lm_linear_discr_*` |
| naive_bayes | GaussianNB | `lm_naive_bayes_*` |
| one_nn | 1-NN | `lm_one_nn_*` |
| elite_nn | 1-NN só no atributo mais importante | `lm_elite_nn_*` |
| relative (7) | ranking relativo dos landmarkers | (c) como ranking; por instância o análogo é o **número de landmarkers que acertam** `lm_n_correct` (b) |

Diferença para o PyHard: CL/CLD vêm de um Naive Bayes calibrado; DS/DCP/TD
de uma árvore. Nenhuma medida do PyHard usa modelos propositalmente fracos
(tocos, 1 atributo), que é o que o landmarking mede: "a instância é fácil
até para um classificador trivial?".

### 1.6 Clustering (8) — classes como clusters

| Medida | Classe | Como / por quê | Protótipo |
|---|---|---|---|
| sil | (a) | silhueta da própria instância (sil é a média) | `cl_silhouette` |
| int, vdb, vdu, ch | (b) | comparam distâncias intra e inter-classe agregadas; por instância: distância média aos da própria classe, aos das outras e a razão (int); vdb/ch por centróide são o `st_centroid_ratio` | `cl_intra_mean_dist`, `cl_inter_mean_dist`, `cl_int_ratio` |
| pb (ponto-bisserial) | (a) | correlação, para a instância, entre as distâncias aos demais e "mesma classe" | `cl_pb` |
| nre, sc | (c) | entropia relativa das classes e número de classes pequenas: só do dataset (por instância degenera na frequência da classe) | — |

### 1.7 Concept (4)

Todas **(a)**: o código do PyMFE calcula um valor por exemplo e só depois
resume (`conceptvar_by_example` etc.). O protótipo chama
`MFEConcept.ft_*` diretamente, em atributos padronizados e distância
euclidiana.

| Medida | Protótipo | Observação |
|---|---|---|
| conceptvar | `co_conceptvar` | no 458 tem Spearman 0,94 com a frequência da classe (MV): os pesos somam sobre todos os exemplos, então classes pequenas têm quase só vizinhos de outra classe |
| wg_dist | `co_wg_dist` | −0,98 com cohesiveness: redundantes entre si |
| impconceptvar | `co_impconceptvar` | 0,82 com o F1 do PyHard |
| cohesiveness | `co_cohesiveness` | |

### 1.8 General (11) e Itemset (2)

| Medida | Classe | Por quê |
|---|---|---|
| nr_inst, nr_attr, nr_num, nr_cat, nr_bin, nr_class, attr_to_inst, inst_to_attr, cat_to_num, num_to_cat | (c) | contagens e razões do dataset; constantes por instância |
| freq_class | (a) | frequência da classe da instância: **já é CB/MV do PyHard** |
| one_itemset, two_itemset | (b) | suporte médio dos itens (valores binarizados) da instância e dos seus pares; o `st_value_commonness` é a versão de um item. Não implementado o de dois itens |

### 1.9 Resumo

| Grupo | (a) | (b) | (c) | Implementadas no protótipo |
|---|---|---|---|---|
| complexity (22; 6 já no PyHard: n1, n2, lsc, c1, c2, t1) | 7 (f2, l1, l2, n3, density, cls_coef, hubs) | 6 (f1, f1v, f3, f4, l3, n4) | 3 (t2–t4) | 7 colunas |
| statistical | 1 (nr_outliers) | 27 | 1 (nr_norm) | 12 colunas |
| info-theory | 4 | 2 | 2 | 5 colunas |
| model-based | 3 | 5 | 6 | 5 colunas |
| landmarking + relative | 7 | 1 (n_correct) | 7 (relative como ranking) | 15 colunas |
| clustering | 2 | 4 | 2 | 5 colunas |
| concept | 4 | 0 | 0 | 4 colunas |
| general + itemset | 1 (freq_class, = PyHard) | 2 | 10 | 0 |

Total: **53 colunas por instância** no protótipo.

## 2. Protótipo

- `isaspace/instance_mfe.py`: uma função por grupo (`statistical`,
  `info_theory`, `model_based`, `landmarking`, `clustering`, `concept`,
  `complexity`) e `extract_all(X, y)`, que roda todas, mede o tempo e
  devolve as falhas sem interromper as demais. Cada função documenta a
  adaptação de cada coluna.
- `scripts/run_instance_mfe.py`: carrega o OpenML 458, exclui BookID, roda
  numa amostra de 100 instâncias e depois nas 841, grava
  `docs/pymfe_instance/features_sample.csv`, `features_full.csv` e
  `timings.json`; com `--pyhard` roda também o PyHard 2.2.4 e o portfólio da
  IC7 (`isaspace.measures`, `isaspace.performance`) nos mesmos dados e grava
  `pyhard_portfolio.csv` e `comparison.csv` (Spearman de cada coluna nova
  com `n_wrong`, com `ih` e com a medida do PyHard mais correlacionada).

```
SSL_CERT_FILE=$(.venv/bin/python -m certifi) .venv/bin/python scripts/run_instance_mfe.py --sample 100 --pyhard
```

Convenções: z-score por atributo nas adaptações estatísticas e nas
distâncias a centróides; min-max nas de complexidade (como o PyMFE);
distância **euclidiana** em tudo (o padrão Gower do grupo complexity do
PyMFE colapsa com atributos discretos, armadilha já vista na IC7);
`StratifiedKFold(10, shuffle, seed 42)` nas quantidades out-of-fold.

## 3. Execução: tempos e falhas

### 3.1 Tempos (`timings.json`, Apple Silicon)

| Etapa | Amostra (100) | Completo (841) |
|---|---|---|
| statistical | 0,27 s | 0,70 s |
| info_theory | 0,00 s | 0,01 s |
| model_based | 0,01 s | 0,11 s |
| landmarking | 0,35 s | 0,61 s |
| clustering | 0,02 s | 0,30 s |
| concept | 0,00 s | 0,04 s |
| complexity | 0,26 s | 0,13 s |
| **total** | **0,92 s** | **1,91 s** |
| PyHard 2.2.4 + portfólio (5 folds), para comparação | — | 2,41 s |

O custo é dominado pelo jackknife de assimetria/curtose (841 × 69 recálculos)
e pelos 10 folds de landmarking; tudo é O(n²) em memória nas matrizes de
distância (841² é pequeno; para datasets de dezenas de milhares de
instâncias seria preciso amostrar, como o PyMFE faz com `lm_sample_frac`).

### 3.2 Falhas e avisos

- **Nenhum grupo falhou** (`failures` vazio na amostra e no completo); nenhum
  NaN nas 53 colunas.
- `mb_leaf_impurity` é **constante 0**: a árvore completa do PyMFE
  (`DecisionTreeClassifier` sem poda) tem folhas puras. Para ter uma pureza de
  folha informativa é preciso a árvore podada (como DCP no PyHard, que usa
  `ccp_alpha`) ou `min_samples_leaf`. Não corrigi: é uma escolha de
  definição, não um bug.
- `cx_hubs`: o igraph avisa que o grafo de mesma classe é desconexo e que a
  centralidade de autovetor "não é significativa" nesse caso; 1 − hub score
  dá 1,0 para componentes inteiras. O PyMFE tem o mesmo comportamento no
  nível de dataset (é a média desses valores). Não corrigi.
- Na amostra de 100, o `StratifiedKFold(10)` avisa que Milton tem só 8
  instâncias; não afeta o completo.
- `cx_f2_overlap_frac` saiu **idêntico ao F1 do PyHard** (Spearman 1,000):
  mesma definição. Mantido só para documentar.

## 4. O que os números dizem (com cautela)

`comparison.csv`, Spearman no dataset completo. Lembrete: 779 de 841
instâncias têm `n_wrong = 0`, então qualquer correlação com `n_wrong` é
dirigida por 62 instâncias; `ih` (1 − probabilidade média da classe
verdadeira) é contínuo e mais informativo aqui.

Mais correlacionadas com a dificuldade, e distância ao PyHard:

| Coluna nova | ρ n_wrong | ρ ih | PyHard mais próxima (ρ) |
|---|---|---|---|
| lm_naive_bayes_correct | −0,40 | −0,20 | kDN (−0,34) |
| mb_tree_correct | −0,39 | −0,34 | DS (−0,36) |
| it_pmi_min | −0,23 | **−0,61** | N2 (−0,29) |
| cl_pb | 0,20 | **0,62** | LSC (0,63) |
| it_joint_surprisal_mean | 0,14 | 0,62 | MV (0,61) |
| st_centroid_ratio | 0,24 | 0,55 | Usefulness (0,75) |
| cx_degree | −0,20 | −0,52 | Usefulness (−0,49) |
| mb_leaf_size_frac | −0,24 | −0,46 | DS (−0,83) |
| cl_silhouette | −0,20 | −0,44 | LSC (−0,75) |
| cx_l1_hinge | 0,16 | 0,34 | Harmfulness (0,32) |

Para calibrar: a medida do PyHard mais correlacionada com `n_wrong` no 458
é kDN (0,30) e com `ih` é DS (0,51). Ou seja, várias candidatas novas ficam
no mesmo patamar ou acima das do PyHard neste dataset.

Redundâncias dentro das novas (\|ρ\| > 0,9): one_nn correct = ptrue e
elite_nn correct = ptrue (1-NN não tem probabilidade); wg_dist × cohesiveness
(−0,98); dist_own_centroid × intra_mean_dist (0,95); conceptvar × frequência
da classe (0,94); inter_mean_dist × wg_dist/cohesiveness (≈0,95).
Com o PyHard (\|ρ\| > 0,8): class_surprisal = MV/CB (1,0),
f2_overlap_frac = F1 (1,0), conceptvar × MV (0,94), intra_mean_dist ×
Usefulness (0,89), dist_own_centroid × Usefulness (0,86), leaf_size_frac × DS
(0,83), hubs × CL (−0,82), impconceptvar × F1 (0,82). No próprio PyHard:
CL = CLD (0,999) e MV = CB (1,0).

## 5. Features prioritárias (3 a 5)

1. **Acertos de landmarkers out-of-fold** (`lm_naive_bayes_correct`,
   `lm_best_node_correct`, `lm_linear_discr_ptrue`, e o agregado
   `lm_n_correct`). Justificativa: é o grupo inteiro de landmarking
   transposto para a instância, sem perda; mede se a instância é fácil até
   para modelos triviais (toco de um atributo, LDA, NB). No 458,
   `lm_naive_bayes_correct` é a coluna mais correlacionada com `n_wrong`
   (−0,40), acima de qualquer medida do PyHard. **Diferença para o PyHard**: CL
   e CLD vêm de um Naive Bayes calibrado, e DS/DCP/TD de uma árvore completa;
   o PyHard não tem modelos fracos nem avaliação out-of-fold por instância.
   Ressalva: é "desempenho de modelo", próximo da variável que a ISA tenta
   explicar; cabe à Profa. Ana decidir se entra como feature (dúvida 3).
2. **Folha out-of-fold da árvore** (`mb_tree_correct`, `mb_leaf_depth`,
   `mb_leaf_size_frac`). Justificativa: o grupo model-based inteiro se
   traduz na folha em que a instância cai; `mb_tree_correct` tem ρ = −0,39
   com `n_wrong`. **Diferença**: TD_U/TD_P/DS/DCP do PyHard usam a árvore
   ajustada com a própria instância; aqui a instância é vista por uma árvore
   que não a conheceu (ρ `mb_leaf_depth` × TD_U = 0,29, ou seja, mede outra
   coisa). `mb_leaf_size_frac` fica perto de DS (0,83) e é a menos nova das
   três.
3. **PMI mínima** (`it_pmi_min`, com `it_pmi_mean` e
   `it_joint_surprisal_mean`). Justificativa: família inteiramente ausente
   do PyHard (teoria da informação); é o valor de atributo mais "atípico"
   da classe da instância. ρ = −0,61 com `ih`, com a medida mais próxima do
   PyHard a só −0,29 (N2). Custa 0,01 s. **Diferença**: o PyHard não tem
   nenhuma medida baseada em distribuição discretizada de atributo × classe.
   Ressalva: depende da discretização (5 bins de igual frequência).
4. **Ponto-bisserial por instância** (`cl_pb`). Justificativa: resume, com um
   número, se as distâncias da instância separam a sua classe das demais; ρ
   = 0,62 com `ih`. **Diferença**: LSC/N2 olham o inimigo mais próximo e o
   conjunto local; `cl_pb` usa todas as distâncias. É a que mais se parece
   com LSC (0,63), mas abaixo do limiar de redundância; `cl_silhouette`
   (−0,75 com LSC) seria a versão redundante.
5. **Perda hinge do SVM linear** (`cx_l1_hinge`, com `cx_l2_correct`).
   Justificativa: é o L1/L2 do PyMFE por instância e a única medida de
   **separabilidade linear** do conjunto; a medida do PyHard mais próxima é
   Harmfulness, a só 0,32. ρ = 0,34 com `ih`. **Diferença**: nenhuma medida do
   PyHard envolve um modelo linear.

Candidata de reserva: `st_centroid_ratio` (razão de distâncias a centróides,
ρ = 0,55 com `ih`), mas 0,75 com Usefulness.

Deixei de fora, apesar de (a): `cx_hubs` (degenera em grafos desconexos),
`co_*` (concept: dominadas pela frequência da classe ou redundantes com F1),
`cx_f2_overlap_frac` e `it_class_surprisal` (iguais a medidas do PyHard).

## 6. Dúvidas para a Profa. Ana

1. **BookID**: excluí porque é uma numeração de livro dentro de cada autor
   e vaza a classe parcialmente (BookID ≥ 8 só ocorre em Shakespeare; Milton
   só em 1 e 2). Confirmar a exclusão. Alternativa: usá-lo só como grupo em
   validação cruzada por livro (GroupKFold), que mediria generalização entre
   livros e provavelmente deixaria o dataset bem menos fácil.
2. **O 458 é fácil demais para ranquear features**: 779 de 841 instâncias
   nenhum algoritmo erra. Vale repetir o protótipo nos quatro datasets da IC7
   (iris, diabetes, blood-transfusion, hill-valley, já em
   `resultados/table_*.csv`) antes de fixar as prioridades? O script aceita
   qualquer (X, y).
3. **Landmarking e folha da árvore são "desempenho"**: `lm_*_correct` e
   `mb_tree_correct` são acertos de modelos, parecidos com a variável que a
   ISA explica (`algo_*`). Entram como features de instância ou ficam como
   diagnóstico? O PyMFE os trata como meta-features; na ISA de instâncias
   isso pode confundir feature com alvo.
4. **Discretização** para o grupo info-theory: 5 bins de igual frequência por
   atributo foi uma escolha minha; o PyMFE usa outra (`transform_num`). Qual
   adotar?
5. **Distância**: usei euclidiana em tudo (Gower colapsa com discretos, como
   já visto); o PyHard usa Gower por padrão. Manter euclidiana padronizada no
   protótipo e comparar com o PyHard reconfigurado para euclidiana?
6. **Artigo do ISA**: usei o Muñoz et al. (2018) do repositório; é o anexo do
   e-mail?
7. **Medidas (b) não implementadas** (f1, f3/f4, l3, n4, class_conc,
   attr_conc, forma da subárvore, two_itemset): vale implementar alguma
   antes da reunião ou a lista com as definições basta?

## 7. O que falta / não foi calculado

- As adaptações (b) listadas na dúvida 7 têm definição, mas não código nem
  números.
- Nenhuma validação em outro dataset: todos os números são do OpenML 458
  sem BookID.
- A comparação com `n_wrong`/`ih` usa o portfólio da IC7 com 5 folds e
  semente 42; outra semente muda as 62 instâncias "difíceis" e, com elas, as
  correlações.
- Não medi tempo em datasets grandes; as matrizes de distância n × n
  (clustering, concept, complexity, cl_pb) e o jackknife limitam o protótipo
  a alguns milhares de instâncias.
- Não há testes automatizados do módulo novo.
