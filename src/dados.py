"""Dados: EuroSAT, splits, subconjuntos rotulados, K views e as duas transformações.

Enunciado, Seções 3.1 (pipeline de dados), 4.2 (dataset sem split não rotulado) e
4.3 (resolução). Uso: ``python -m src.dados`` (da raiz do repositório) (baixa o EuroSAT e gera tudo em ``results/``).

Os dois pipelines de transformação nunca se misturam (Seção 3.1):

* treino: ``lightly`` ``VICRegViewTransform`` aplicado K vezes por imagem, UMA vez,
  e salvo em ``views.npy``. B e C treinam só a partir dessas views;
* avaliação: ``to_student`` / ``to_teacher``, determinísticas (resize, center crop,
  normalização), aplicadas às imagens originais em toda extração de features.

Também ficam aqui os utilitários pequenos usados pelos outros scripts (log e JSON).
"""

import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import src.config as C

log = logging.getLogger("dados")

# Normalização do ImageNet: a que o professor DINO espera; usada também no aluno.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# =============================================================================
# Utilitários (log e JSON)
# =============================================================================
def iniciar_log() -> None:
    """Log no console e em ``RESULTS/log.txt`` (append), com horário."""
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)-10s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S", force=True,
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(C.RESULTS / "log.txt", mode="a", encoding="utf-8")])
    for ruidoso in ("PIL", "matplotlib", "urllib3", "httpx", "huggingface_hub", "fsspec"):
        logging.getLogger(ruidoso).setLevel(logging.WARNING)
    logging.getLogger("main").info("===== %s%s =====", " ".join(sys.argv), " [MODO RÁPIDO]" if C.RAPIDO else "")


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"não serializável: {type(o)}")


def salvar_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def ler_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def salvar_config() -> None:
    """Cópia das constantes efetivas em ``RESULTS/config.json`` (só na primeira execução)."""
    path = C.RESULTS / "config.json"
    if not path.exists():
        salvar_json({k: v for k, v in vars(C).items() if k.isupper()}, path)


# =============================================================================
# Arrays e splits — Enunciado, Seção 4.2
# =============================================================================
def preparar_arrays() -> None:
    """EuroSAT -> arrays uint8 (N,64,64,3) em ``CACHE/``, com divisão estratificada fixa 80/20.

    Enunciado, Seção 4.2: o pool não rotulado (pré-treino de B e destilação de C) é o
    split de treino SEM rótulos; as sondas usam frações do mesmo treino COM rótulos;
    o teste só é usado na avaliação.
    """
    if (C.CACHE / "X_test.npy").exists():
        log.info("Arrays já existem em %s — pulando.", C.CACHE)
        return
    from torchvision.datasets import EuroSAT

    ds = EuroSAT(root=str(C.DATA_DIR), download=True)
    samples, y = ds.samples, np.asarray(ds.targets, dtype=np.int64)
    if C.MAX_IMAGES:  # modo rápido: subconjunto estratificado, antes de ler as imagens
        keep, _ = train_test_split(np.arange(len(y)), train_size=C.MAX_IMAGES, stratify=y, random_state=C.SPLIT_SEED)
        keep = np.sort(keep)
        samples, y = [samples[i] for i in keep], y[keep]
    log.info("EuroSAT: %d imagens, classes=%s", len(y), ds.classes)
    X = np.stack([np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)
                  for p, _ in tqdm(samples, desc="lendo EuroSAT")])

    i_tr, i_te = train_test_split(np.arange(len(y)), test_size=C.TEST_FRACTION, stratify=y,
                                  random_state=C.SPLIT_SEED)
    C.CACHE.mkdir(parents=True, exist_ok=True)
    arrays = {"X_unlabeled": X[i_tr], "X_train": X[i_tr], "y_train": y[i_tr], "X_test": X[i_te], "y_test": y[i_te]}
    for nome, arr in arrays.items():
        np.save(C.CACHE / f"{nome}.npy", arr)
        log.info("  %-12s shape=%s", nome, arr.shape)
    (C.CACHE / "classes.txt").write_text("\n".join(ds.classes), encoding="utf-8")
    log.info("Distribuição de classes (treino): %s", np.bincount(y[i_tr]).tolist())
    log.info("Distribuição de classes (teste):  %s", np.bincount(y[i_te]).tolist())


def carregar_split(nome: str):
    """``"train"``/``"test"`` -> (X, y); ``"unlabeled"`` -> (X, None): o pool não tem rótulos (Seção 4.2)."""
    if nome == "unlabeled":
        return np.load(C.CACHE / "X_unlabeled.npy", mmap_mode="r"), None
    return np.load(C.CACHE / f"X_{nome}.npy", mmap_mode="r"), np.load(C.CACHE / f"y_{nome}.npy")


def nomes_das_classes() -> list[str]:
    return (C.CACHE / "classes.txt").read_text(encoding="utf-8").splitlines()


# =============================================================================
# Subconjuntos rotulados — Enunciado, Seção 3.1 (gerados UMA vez)
# =============================================================================
def gerar_subconjuntos_rotulados() -> None:
    """Exatamente o código da Seção 3.1: frações x sorteios estratificados, salvos uma vez."""
    path = C.RESULTS / "label_subsets.pkl"
    if path.exists():
        log.info("label_subsets.pkl já existe — NÃO é regenerado (mesmos subconjuntos para todos).")
        return
    _, y_train = carregar_split("train")
    subsets = {}
    for frac in C.LABEL_FRACTIONS:
        for draw in range(C.N_DRAWS):
            if frac == 1.0:
                subsets[(frac, draw)] = np.arange(len(y_train))
            else:
                idx, _ = train_test_split(np.arange(len(y_train)), train_size=frac,
                                          stratify=y_train, random_state=draw)
                subsets[(frac, draw)] = idx
            log.info("  frac=%.2f draw=%d: n=%d (menor classe: %d)", frac, draw, len(subsets[(frac, draw)]),
                     np.bincount(y_train[subsets[(frac, draw)]]).min())
    with open(path, "wb") as f:
        pickle.dump(subsets, f)


def carregar_subconjuntos() -> dict:
    with open(C.RESULTS / "label_subsets.pkl", "rb") as f:
        return pickle.load(f)


# =============================================================================
# Transformação de TREINO: K views pré-geradas — Enunciado, Seções 3.1 e 3.9
# =============================================================================
def transformacao_de_treino():
    """Aumento do VICReg do ``lightly`` (Seção 3.1: "use it rather than writing your own").

    ``normalize=None``: devolve float em [0,1]; a normalização é a mesma de ``to_student``.
    """
    from lightly.transforms.vicreg_transform import VICRegViewTransform

    return VICRegViewTransform(input_size=C.IMG_SIZE, min_scale=C.MIN_SCALE, normalize=None)


class _ViewDataset(Dataset):
    """Aplica a transformação de treino a cada imagem do pool (sem rótulos).

    O array é aberto com ``mmap_mode`` dentro de cada worker (não é copiado ao
    serializar o dataset para os processos do DataLoader no Windows).
    """

    def __init__(self):
        self.path = C.CACHE / "X_unlabeled.npy"
        self.n = np.load(self.path, mmap_mode="r").shape[0]
        self.arr = None
        self.transform = transformacao_de_treino()

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.arr is None:
            self.arr = np.load(self.path, mmap_mode="r")
        view = self.transform(Image.fromarray(np.asarray(self.arr[i])))
        return (view.clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0)  # uint8 (H,W,3)


def gerar_views() -> None:
    """``CACHE/views.npy`` (N, K, 64, 64, 3) uint8: K passadas, semente ``1000 + k`` cada.

    Enunciado, Seção 3.9 ("Caching the teacher"): com um conjunto finito de views, as
    features do professor são calculadas uma vez e as MESMAS views servem a B e a C.
    """
    path = C.CACHE / "views.npy"
    if path.exists():
        log.info("views.npy já existe — pulando.")
        return
    ds = _ViewDataset()
    tmp = path.with_suffix(".tmp.npy")
    views = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8,
                                      shape=(len(ds), C.N_VIEWS, C.IMG_SIZE, C.IMG_SIZE, 3))
    log.info("Gerando %d views x %d imagens (%.2f GB)...", C.N_VIEWS, len(ds), views.nbytes / 1024**3)
    for k in range(C.N_VIEWS):
        loader = DataLoader(ds, batch_size=512, shuffle=False, num_workers=C.NUM_WORKERS,
                            generator=torch.Generator().manual_seed(1000 + k))
        start = 0
        for batch in tqdm(loader, desc=f"view {k + 1}/{C.N_VIEWS}"):
            views[start:start + len(batch), k] = batch.numpy()
            start += len(batch)
    views.flush()
    del views
    tmp.replace(path)  # escrita atômica: um arquivo parcial nunca é usado


# =============================================================================
# Transformação de AVALIAÇÃO (determinística) — Enunciado, Seções 3.1 e 3.3
# =============================================================================
def _normalizar(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def to_student(x_uint8: torch.Tensor, size: int = C.IMG_SIZE) -> torch.Tensor:
    """Entrada do aluno: NHWC uint8 -> resize do menor lado + center crop -> normalização ImageNet.

    Seção 3.1, "Evaluation transform": nada aleatório. A 64 px o resize/crop é a
    identidade; a mesma função normaliza as views (já aumentadas) no treino.
    """
    x = x_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    h, w = x.shape[-2:]
    if (h, w) != (size, size):
        scale = size / min(h, w)
        nh, nw = max(size, round(h * scale)), max(size, round(w * scale))
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=scale < 1)
        top, left = (nh - size) // 2, (nw - size) // 2
        x = x[..., top:top + size, left:left + size]
    return _normalizar(x)


def to_teacher(x_uint8: torch.Tensor, res: int = C.TEACHER_RES) -> torch.Tensor:
    """Entrada do professor: upsample bicúbico para 224 px + normalização ImageNet.

    Seção 3.3: o professor recebe a resolução e a normalização dele; um ViT com
    patch 16 precisa de ~224 px, então as imagens de 64 px são ampliadas.
    """
    x = x_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(res, res), mode="bicubic", align_corners=False).clamp_(0, 1)
    return _normalizar(x)


class ArrayDataset(Dataset):
    """Dataset trivial sobre um array uint8 (N,H,W,3), para extrair features."""

    def __init__(self, X):
        self.X = X

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return torch.from_numpy(np.array(self.X[i]))  # cópia: o memmap é somente leitura


def main() -> None:
    iniciar_log()
    salvar_config()
    preparar_arrays()
    gerar_subconjuntos_rotulados()
    gerar_views()
    log.info("Transformação de treino (lightly VICRegViewTransform):\n%r", transformacao_de_treino().transform)


if __name__ == "__main__":
    main()
