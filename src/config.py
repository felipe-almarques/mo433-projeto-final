"""Constantes do experimento (hiperparâmetros, sementes e caminhos).

Só constantes: nenhum script altera estes valores em tempo de execução. B e C leem
exatamente os mesmos campos de treino, então o "mesmo orçamento" da Seção 3.4 do
enunciado vale por construção.

ATENÇÃO: o cache confere só se o arquivo de saída existe. Ao mudar qualquer valor
aqui, apague ``results/eurosat/`` (ou os arquivos que dependem do valor alterado).

Modo rápido: com a variável de ambiente ``MO433_RAPIDO=1``, algumas constantes são
sobrescritas (bloco no fim) para testar o pipeline inteiro em poucos minutos, em
``results/rapido/``. Os números desse modo nunca vão para o relatório.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   # raiz do repositório (este arquivo está em src/)
DATA_DIR = ROOT / "data"
RESULTS = ROOT / "results" / "eurosat"

# ------------------------------------------------------------------ dados (Seções 3.1, 4.2, 4.3)
IMG_SIZE = 64            # resolução nativa do EuroSAT (entrada do aluno)
TEST_FRACTION = 0.2      # EuroSAT não tem split oficial de teste: divisão fixa 80/20
SPLIT_SEED = 0
MAX_IMAGES = None        # None = EuroSAT inteiro (27 000); o modo rápido usa um subconjunto
N_VIEWS = 8              # K views pré-geradas por imagem (Seção 3.9, "Caching the teacher")
MIN_SCALE = 0.2          # escala mínima do RandomResizedCrop (Seção 4.3: reduzir a faixa de escala)
NUM_WORKERS = 6          # ATENÇÃO: as sementes dos workers dependem deste número -> muda as views

# ------------------------------------------------- treino, iguais para B e C (Seção 3.4)
EPOCHS = 100             # escolhido após o benchmark (Seção 3.9); é o valor dos resultados atuais
BATCH_SIZE = 256
LR_DEFAULT = 1e-3        # AdamW ~1e-3 (Seção 3.4); o valor usado vem do ajuste (tuning.json)
WEIGHT_DECAY = 0.05
WARMUP_EPOCHS = 3
VICREG_HIDDEN = VICREG_OUT = 2048
DISTILL_HIDDEN = 2048    # projetor da destilação, padrão da Seção 3.5
LR_GRID = [5e-4, 1e-3, 2e-3]   # ajuste simétrico B/C (Seção 3.6, último parágrafo)

# ---------------------------------- família de alunos (Seção 2.1) e sementes (Seção 2)
STUDENT_SIZES = {"small": 0.5, "large": 1.5}   # multiplicador de largura: regra de escala única
SEEDS = {"small": [0, 1, 2], "large": [0, 1]}

# ------------------------------------------------------------------ professor (Seção 3.3)
TEACHER_NAME = "vit_small_patch16_224.dino"     # checkpoint oficial dino_deitsmall16 (Caron et al., 2021)
TEACHER_RES = 224
TEACHER_DIM = 384
# TODO(autores): conferir no artigo do DINO e substituir (Seções 3.3 e 3.4 pedem o custo DO ARTIGO).
#   Valor atual (2688) = extrapolação do README do repositório do DINO: ViT-S/16, 100 épocas em
#   8 GPUs V100 = 1,75 dia -> 8 * 1,75 * 24 = 336 GPU-h por 100 épocas; x 8 (800 épocas) = 2688.
#   Fonte a usar: Caron et al., "Emerging Properties in Self-Supervised Vision Transformers",
#   ICCV 2021, tabela de tempo e memória (ViT-S/16, "two 8-GPU machines" = 16 GPUs). Conta:
#   horas_por_100_épocas_com_multi-crop_2x224+10x96 (da tabela) * 8 * 16 = GPU-h das 800 épocas.
TEACHER_PRETRAIN_GPU_HOURS = 2688.0

# ------------------------------------------------------------------ sondas (Seção 3.6)
LABEL_FRACTIONS = [0.01, 0.10, 0.50, 1.00]
N_DRAWS = 3              # subconjuntos rotulados independentes por fração
RBF_MAX_SAMPLES = 10_000
LINEAR_C_GRID = [1e-3, 1e-2, 1e-1, 1.0]
RBF_C_GRID = [0.1, 1.0, 10.0, 100.0]
RBF_GAMMA_MULT_GRID = [0.1, 1.0, 10.0]   # gamma = mult / n_features
LINEAR_MAX_ITER = 5000

# ------------------------------------------- ablação (Seção 5): quantidade de dados não rotulados
ABLATION_DATA_FRACTIONS = [0.5]

# ------------------------------------------------------------- benchmark / diagnósticos
LATENCY_BATCH_GPU, LATENCY_BATCH_CPU = 256, 1
WARMUP_ITERS, TIMED_ITERS, TIMED_ITERS_CPU = 10, 50, 20
TSNE_MAX_POINTS = 3000

# ------------------------------------------------------------------ modo rápido
RAPIDO = os.environ.get("MO433_RAPIDO") == "1"
if RAPIDO:
    RESULTS = ROOT / "results" / "rapido"
    MAX_IMAGES = 2500    # subconjunto estratificado -> pool/treino de 2 000 e teste de 500
    N_VIEWS = 2
    EPOCHS = 2
    WARMUP_EPOCHS = 1
    BATCH_SIZE = 64
    SEEDS = {"small": [0, 1], "large": [0]}
    N_DRAWS = 2
    VICREG_HIDDEN = VICREG_OUT = DISTILL_HIDDEN = 256

TUNE_EPOCHS = 1 if RAPIDO else max(5, EPOCHS // 4)   # = 25 no estudo completo

# Pasta de saída alternativa, para treinar do zero sem tocar nos resultados de referência
# versionados em results/eurosat/. Ex.: MO433_RESULTS=results/eurosat_novo bash run_all.sh
if os.environ.get("MO433_RESULTS"):
    RESULTS = Path(os.environ["MO433_RESULTS"])
    RESULTS = RESULTS if RESULTS.is_absolute() else ROOT / RESULTS
CACHE = RESULTS / "cache"
FEATURES = RESULTS / "features"
