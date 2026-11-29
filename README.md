# MO433 — Destilando representações não supervisionadas em modelos pequenos

Medimos se destilar um ViT auto-supervisionado congelado (DINO ViT-S/16) numa convnet pequena (C)
vale mais do que treinar a mesma convnet do zero com um método auto-supervisionado (B), no EuroSAT,
com dois tamanhos de aluno e uma ablação de quantidade de dados não rotulados.

| Linha | Encoder | Papel |
|---|---|---|
| A | Aluno com inicialização aleatória, sem treino | Linha de base |
| B | Aluno treinado do zero com **VICReg** (`lightly`) | A comparação |
| C | O mesmo aluno, **destilado** do ViT-S/16 DINO congelado (perda cosseno) | O pipeline proposto |
| D | O professor, congelado | Teto e referência de custo |

Os quatro encoders são avaliados pela **mesma** função (`treino.avaliar_encoder`).
A especificação completa da implementação está em [`docs/ESPECIFICACAO.md`](docs/ESPECIFICACAO.md).

<!-- ## Mapa arquivo: seção do enunciado

Cada função relevante tem um comentário `Enunciado, Seção X.Y` no código.

| Arquivo / função | O que faz | Seções |
|---|---|---|
| `src/config.py` | todas as constantes (sementes, grades, orçamento igual para B e C) | 2, 3.4, 3.9 |
| `src/dados.py` → `preparar_arrays`, `carregar_split` | EuroSAT, split 80/20 fixo, pool **sem rótulos** | 4.2 |
| `src/dados.py` → `gerar_subconjuntos_rotulados` | subconjuntos rotulados gerados uma vez (código do enunciado) | 3.1 |
| `src/dados.py` → `gerar_views` | K = 8 views do `lightly` pré-geradas (mesmas para B e C) | 3.1, 3.9, 4.3 |
| `src/dados.py` → `to_student`, `to_teacher` | transformação de avaliação determinística; 224 px para o professor | 3.1, 3.3 |
| `src/modelos.py` → `StudentNet`, `build_student` | aluno residual próprio, regra de escala única (largura), justificativas no docstring | 2.1, 3.2, 4.3 |
| `src/modelos.py` → `build_teacher` | ViT-S/16 DINO público, congelado, token CLS | 3.2, 3.3 |
| `src/modelos.py` → projetores, `custo_encoder` | VICReg (`lightly`) e Linear-BN-GELU-Linear; params, FLOPs, latência | 3.4, 3.5, 3.8 |
| `src/treino.py` passo 1 | vazão do loader, do passo de B/C por tamanho e do professor; projeção de tempo | 3.8, 3.9 |
| `src/treino.py` passo 2 | linha D, sanidade do professor (falha se reprovar), cache das views, GPU-h | 3.3, 3.4, 3.9 |
| `src/treino.py` passo 3 | mesma grade de lr e mesmo esforço para B e C (validação no treino) | 3.6 |
| `src/treino.py` passo 4 → `treinar_aluno` | um único laço para B e C; checkpoint, perda por época, checagem de colapso | 3.4, 3.5, 5 |
| `src/treino.py` passo 5 | linha A com BatchNorm em `eval()` (estatísticas *default*) | 2 |
| `src/treino.py` passo 6 | C e γ das SVMs por CV no treino (B small, 100%), depois congelados | 3.6 |
| `src/treino.py` passo 7 | k-NN, SVM linear, SVM RBF em 1/10/50/100%; k-means (NMI/ARI); t-SNE | 3.6, 3.7 |
| `src/resultados.py` | tabelas, lacuna C − B com veredito, ablação, custo, figuras, `summary.md` | 3.8, 5, 6 | -->

## Como reproduzir do zero

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # versões fixadas; torch cu128
python -m src.dados        # baixa o EuroSAT, splits, subconjuntos rotulados, K views
python -m src.treino       # passos 1–7 (retomável: rode de novo após interrupção)
python -m src.resultados   # tabelas, figuras e summary.md (segundos, sem GPU)
```

**Atenção:** `results/eurosat/` já contém os resultados de referência (versionados), e o pipeline
pula todo passo cuja saída já existe. Os comandos acima, sozinhos, apenas regeneram as tabelas e
figuras a partir deles (para isso basta `python -m src.resultados`, que não usa GPU nem o dataset).
Para **treinar tudo do zero** sem apagar a referência, aponte a saída para uma pasta nova com a
variável `MO433_RESULTS`. Os scripts abaixo fazem isso por você.

**Windows (PowerShell):** `run_all.ps1`

```powershell
.\run_all.ps1 rapido     # teste do pipeline em minutos -> results/rapido/ (números NÃO valem)
.\run_all.ps1 completo   # estudo inteiro do zero        -> results/eurosat_novo/ (~3 h na RTX 4060)
.\run_all.ps1 ambos      # rápido primeiro e, se passar, o completo
```

Se o PowerShell recusar executar scripts, use
`powershell -ExecutionPolicy Bypass -File run_all.ps1 completo`.

**Linux/macOS ou Git Bash:** `run_all.sh` (a sintaxe `VAR=valor comando` só funciona no bash)

```bash
MO433_RAPIDO=1 bash run_all.sh                       # teste rápido -> results/rapido/
MO433_RESULTS=results/eurosat_novo bash run_all.sh   # estudo completo -> results/eurosat_novo/
```

**Rodando os scripts separadamente no PowerShell:** defina a variável antes, com `$env:`. Ela vale
para os três scripts e até você fechar o terminal:

```powershell
$env:MO433_RESULTS = "results/eurosat_novo"   # ou: $env:MO433_RAPIDO = "1"
python -m src.dados; python -m src.treino; python -m src.resultados
Remove-Item Env:MO433_RESULTS                 # volta ao padrão (results/eurosat/)
```

Depois, compare `results/eurosat_novo/summary.md` com `results/eurosat/summary.md`.

Tempo aproximado na máquina abaixo:

| Etapa | Tempo |
|---|---|
| `src/dados.py` (download + leitura + 8 views) | ~3 min |
| `src/treino.py` passo 1 (benchmark) | ~2 min |
| passo 2 (linha D + cache de 172 800 views no professor) | ~2 min |
| passo 3 (6 treinos curtos de ajuste, 25 épocas) | ~10 min |
| passo 4 (20 treinos de 100 épocas) | ~2 h (B small ≈ 9 min, B large ≈ 16 min, C small ≈ 3 min, C large ≈ 6 min; metade na ablação) |
| passos 5–7 (linha A, CV das SVMs, sondas de 26 encoders, t-SNE) | dezenas de minutos (as sondas agora rodam em sequência) |
| `src/resultados.py` | segundos |

- **Retomada:** `treino.py` pode ser interrompido e relançado; passos e treinos concluídos são
  pulados (`runs/<nome>/summary.json` marca um treino como concluído). Um treino interrompido no
  meio recomeça do zero, porque o checkpoint só é salvo no fim.
- **Invalidação:** o cache confere só se o arquivo de saída existe. Ao mudar qualquer constante de
  `config.py`, use uma pasta nova (`MO433_RESULTS=...`) ou apague a pasta de saída inteira — não só
  alguns arquivos, para não misturar saídas antigas e novas.
- **Teste rápido do pipeline** (poucos minutos, números **não** valem para o relatório):
  `.\run_all.ps1 rapido` ou `MO433_RAPIDO=1 bash run_all.sh` → `results/rapido/` (2 000 imagens
  no pool, 2 épocas, 2 views, sementes reduzidas). Como os passos prontos são pulados, apague
  `results/rapido/` antes de repetir o teste depois de mudar o código.
- **Log:** console + `log.txt` na pasta de saída (configuração, hardware, cada época de cada treino).

## Hardware (de `results/eurosat/benchmark.json`)

NVIDIA GeForce RTX 4060 (8 GB), CUDA 12.8, cuDNN 9.19, 12 CPUs, Windows 11, Python 3.13.7,
PyTorch 2.11.0. Latência medida em GPU com batch 256 em fp16 e em CPU com batch 1 em fp32, após 10
iterações de aquecimento (média de 50 batches na GPU e 20 na CPU).

## Escolhas declaradas

- **Dataset: EuroSAT** (27 000 imagens 64×64, 10 classes), fora do ImageNet, como exige a Seção 4.2.
- **Splits:** divisão estratificada fixa 80/20 (`random_state=0`). Pool não rotulado = as 21 600
  imagens de treino **sem rótulos** (o array do pool nem contém rótulos); sondas = frações 1/10/50/100%
  do mesmo treino **com** rótulos (3 sorteios estratificados por fração); teste (5 400) usado só na
  avaliação. Pool e sondas se sobrepõem, o que é prática padrão e não vaza rótulos.
- **Professor:** `timm` `vit_small_patch16_224.dino` (checkpoint oficial `dino_deitsmall16`, Caron et
  al. 2021; 21,7 M parâmetros), pooling pelo **token CLS** (dim. 384), entrada ampliada a **224 px
  (bicúbico)** com normalização ImageNet, sempre em `eval()`, `no_grad` e **fp16**. Custo de
  pré-treino em `config.TEACHER_PRETRAIN_GPU_HOURS` (há um `TODO` para conferir no artigo).
- **Aluno:** `StudentNet`, residual, 4 estágios × 2 blocos, stem 3×3/2 sem max-pool (adaptado a 64 px),
  BN + ReLU, *global average pooling*, sem cabeça. Tamanhos pela largura apenas:
  small (m = 0,5; 0,70 M parâmetros; dim. 128) e large (m = 1,5; 6,28 M; dim. 384).
- **Método de B: VICReg** (`lightly`, λ = 25, μ = 25, ν = 1; projetor 2048-2048-2048), o padrão sugerido.
  Ressalva: C vs B difere na fonte de supervisão **e** no objetivo (cosseno × VICReg).
- **Orçamento igual em B e C:** mesmo laço (`treinar_aluno`), mesmas views, 100 épocas, batch 256,
  AdamW (wd 0,05), warm-up de 3 épocas + cosseno, bf16, `channels_last`; lr escolhido pela mesma grade
  {5e-4, 1e-3, 2e-3} para os dois (ambos escolheram 2e-3).
- **K = 8 views** pré-geradas por imagem (`VICRegViewTransform`, `min_scale = 0,2`); B sorteia 2 views
  diferentes, C sorteia 1, a mesma que o professor viu (features do professor em cache, calculadas uma vez).
- **Linha A:** BatchNorm em `eval()` com as estatísticas *default* (média 0, variância 1).
- **Sondas:** L2 + `StandardScaler` ajustado só no subconjunto de treino; k-NN cosseno com
  k = min(20, n_por_classe); C e γ escolhidos uma vez por CV de 3 folds em B small semente 0 a 100% e
  congelados, com **γ como multiplicador de 1/d** (as dimensões diferem: 128/384); **SVM RBF
  subamostrado a 10 000** exemplos (estratificado) a 50% e 100%.
- **Sementes:** 3 (small) e 2 (large) para A, B e C; o *spread* inclui os sorteios de rótulos; para
  o large as execuções individuais também são mostradas. Diferenças menores que o *spread* são
  "inconclusivas".
- **Ablação:** 50% vs 100% do pool não rotulado, com as **mesmas épocas** (portanto metade dos passos),
  nos dois tamanhos, mesmas sementes e sondas.

## Onde ficam as saídas

`results/eurosat/`:

- `summary.md` — resumo com todas as tabelas (comece por aqui);
- `results_table.csv`, `gap_table.csv`, `ablation_grid.csv`, `diagnostics_table.csv`, `cost_table.csv`;
- `fig_label_efficiency.png` (figura principal), `fig_label_efficiency_all_probes.png`,
  `fig_gap_vs_params.png`, `fig_ablation.png`, `fig_tsne_small.png`, `fig_tsne_large.png`,
  `fig_training_curves.png`;
- dados intermediários: `benchmark.json`, `teacher_sanity.json`, `teacher_cost.json`, `tuning.json`,
  `probe_hparams.json`, `probe_results.csv`, `diagnostics.csv`, `probes/*.json`, `runs/*/` (`history.csv`,
  `summary.json`; `checkpoint.pt` não é versionado), `label_subsets.pkl`, `tsne.npz`.

`results/stl10/` guarda os resultados de um experimento anterior com STL-10 (dataset do ImageNet),
que não faz parte desta versão do código.
