# MO433 — Destilando representações não supervisionadas em modelos pequenos

Comparamos, no **EuroSAT**, destilar um ViT auto-supervisionado congelado (DINO ViT-S/16) numa
convnet pequena (C) com treinar a mesma convnet do zero com VICReg (B), em dois tamanhos de aluno,
com uma ablação de quantidade de dados não rotulados (50% vs 100%).

| Linha | Encoder | Papel |
|---|---|---|
| A | Aluno com inicialização aleatória, sem treino | Linha de base |
| B | Aluno treinado do zero com **VICReg** (`lightly`) | A comparação |
| C | O mesmo aluno, **destilado** do ViT-S/16 DINO congelado (perda cosseno) | O pipeline proposto |
| D | O professor, congelado | Teto e referência de custo |

## Instalação

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt                     # versões fixadas; torch cu128
```

## Como rodar

O pipeline tem três etapas: `src.dados` (download do EuroSAT, splits, subconjuntos rotulados,
views), `src.treino` (benchmark, professor, ajuste, treinos de B e C, linha A, sondas e
diagnósticos) e `src.resultados` (tabelas, figuras e `summary.md`). Passos cuja saída já existe
são pulados, então `src.treino` pode ser interrompido e relançado.

### Rápido: gerar tabelas e figuras a partir dos resultados versionados

`results/eurosat/` já contém as saídas dos treinos usados no relatório. Para regenerar todas as
tabelas e figuras a partir delas (segundos, sem GPU e sem baixar o dataset):

```bash
python -m src.resultados
```

### Completo: treinar tudo do zero

Grava em `results/eurosat_novo/`, sem tocar na referência (~3 h numa RTX 4060):

```powershell
.\run_all.ps1 completo                      # Windows (PowerShell)
```
```bash
MO433_RESULTS=results/eurosat_novo bash run_all.sh   # Linux/macOS/Git Bash
```

Depois, compare `results/eurosat_novo/summary.md` com `results/eurosat/summary.md`.

### Teste do pipeline (opcional)

Roda o pipeline inteiro em poucos minutos com 2 000 imagens, 2 épocas e menos sementes, em
`results/rapido/`. Serve só para conferir que tudo executa; **os números não valem**.

```powershell
.\run_all.ps1 rapido                        # Windows (PowerShell)
```
```bash
MO433_RAPIDO=1 bash run_all.sh              # Linux/macOS/Git Bash
```

Se o PowerShell bloquear scripts: `powershell -ExecutionPolicy Bypass -File run_all.ps1 completo`.
Ao mudar qualquer constante de `src/config.py`, use uma pasta de saída nova ou apague a antiga.

## Saídas (Seção 3.8)

Todas geradas por `python -m src.resultados` na pasta de resultados:

| Arquivo | Conteúdo |
|---|---|
| `summary.md` | resumo com todas as tabelas (comece por aqui) |
| `results_table.csv` | acurácia por encoder × fração de rótulos × sonda (média ± desvio), parâmetros e latência |
| `gap_table.csv`, `fig_gap_vs_params.png` | lacuna C − B com *spread*, e contra o nº de parâmetros do aluno |
| `ablation_grid.csv`, `fig_ablation.png` | ablação (50% vs 100% do pool) × tamanho do aluno |
| `diagnostics_table.csv` | k-means (NMI/ARI) no teste |
| `cost_table.csv` | GPU-h de B, C e do professor (incluindo o pré-treino publicado) e pontos de acurácia por GPU-h |
| `fig_label_efficiency.png` | curva de eficiência de rótulos (SVM linear; figura principal) |
| `fig_label_efficiency_all_probes.png` | k-NN, SVM linear e SVM RBF |
| `fig_tsne_small.png`, `fig_tsne_large.png` | painel de t-SNE dos quatro encoders |
| `fig_training_curves.png` | perda e desvio padrão dos embeddings por época (checagem de colapso) |

Dados intermediários (gerados por `src.treino`): `benchmark.json`, `teacher_sanity.json`,
`tuning.json`, `probe_hparams.json`, `probe_results.csv`, `diagnostics.csv`, `runs/*/history.csv`,
`label_subsets.pkl`.

## Configuração usada

- **Dataset:** EuroSAT (27 000 imagens 64×64, 10 classes), fora do ImageNet. Split estratificado
  fixo 80/20: pool não rotulado = as 21 600 imagens de treino sem rótulos; sondas = 1/10/50/100%
  do mesmo treino com rótulos (3 sorteios por fração); teste (5 400) só na avaliação.
- **Professor (D):** `timm` `vit_small_patch16_224.dino` (21,7 M parâmetros), token CLS (dim. 384),
  entrada ampliada a 224 px, `eval()`, `no_grad`, fp16.
- **Aluno:** `StudentNet` própria (residual, 4 estágios × 2 blocos, stem 3×3/2 sem max-pool, BN +
  ReLU, *global average pooling*). Escala só pela largura: small (0,70 M, dim. 128) e large
  (6,28 M, dim. 384).
- **B:** VICReg (`lightly`). Ressalva: C vs B difere na fonte de supervisão **e** no objetivo.
- **Orçamento igual em B e C:** 100 épocas, batch 256, AdamW, warm-up + cosseno, mesmo lr escolhido
  pela mesma grade; K = 8 views pré-geradas por imagem, as mesmas para B e C (professor em cache).
- **A:** BatchNorm em `eval()` com estatísticas *default*.
- **Sondas:** L2 + `StandardScaler`; k-NN cosseno com k = min(20, n_por_classe); SVM linear e RBF
  com C/γ escolhidos uma vez por CV em B small a 100% e congelados; RBF subamostrado a 10 000.
- **Sementes:** 3 (small) e 2 (large) para A, B e C.
- **Hardware:** NVIDIA RTX 4060 (8 GB), CUDA 12.8, Windows 11, Python 3.13, PyTorch 2.11.
  Latência em GPU (batch 256, fp16) e CPU (batch 1, fp32), após 10 iterações de aquecimento.
