"""Treino e avaliação: benchmark, professor (D), ajuste de lr, treinos B/C, linha A, sondas.

Uso: ``python -m src.treino`` (da raiz do repositório) (depois de ``python -m src.dados``). Os passos rodam em ordem e
cada um é pulado se a sua saída já existe, então o script pode ser interrompido e
relançado. Um treino interrompido no meio recomeça do zero (o checkpoint só é salvo
no fim; ``summary.json`` é escrito por último e marca a execução como concluída).

    Passo 1  benchmark de vazão e custo dos encoders      Enunciado, Seções 3.8 e 3.9
    Passo 2  professor: linha D, sanidade, cache das views Seções 3.3 e 3.9
    Passo 3  ajuste simétrico de lr para B e C             Seção 3.6 (último parágrafo)
    Passo 4  treinos B e C (estudo principal + ablação)    Seções 3.4, 3.5 e 5
    Passo 5  linha A (aluno aleatório, sem treino)         Seção 2
    Passo 6  hiperparâmetros das SVMs, escolhidos UMA vez  Seção 3.6
    Passo 7  sondas e diagnósticos para TODOS os encoders  Seções 3.6 e 3.7
"""

import csv
import logging
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import SVC, LinearSVC
from torch.utils.data import DataLoader

import src.config as C
from src.dados import (ArrayDataset, _ViewDataset, carregar_split, carregar_subconjuntos, iniciar_log, ler_json,
                   salvar_json, to_student, to_teacher)
from src.modelos import (aluno_de_checkpoint, build_student, build_teacher, custo_encoder, distill_projector, n_params,
                     vicreg_projector)

log = logging.getLogger("treino")


# =============================================================================
# Utilitários
# =============================================================================
def dispositivo() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    log.warning("CUDA indisponível: usando CPU (MUITO mais lento).")
    return torch.device("cpu")


def descrever_hardware() -> dict:
    """GPU, memória, CUDA e versões (Seção 3.9: "State your hardware in the report")."""
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "cpu_count": os.cpu_count(), "platform": sys.platform}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_memory_gb=round(p.total_memory / 1024**3, 2), cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version())
    return info


def set_seed(seed: int) -> None:
    """Sementes de random/numpy/torch. cuDNN benchmark ligado: a variação residual entra no desvio entre sementes."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def nome_execucao(row: str, size: str, seed: int, data_frac: float = 1.0, tag: str = "") -> str:
    """Ex.: ``B_small_seed0``, ``C_large_seed1_data50``, ``B_small_seed0_tune_lr0.001``."""
    nome = f"{row}_{size}_seed{seed}"
    if data_frac < 1.0:
        nome += f"_data{int(round(data_frac * 100))}"
    return nome + (f"_{tag}" if tag else "")


def indices_do_pool(n: int, frac: float) -> np.ndarray:
    """Subconjunto do pool para a ablação (Seção 5): os mesmos índices para B, C e sementes; 50% ⊂ 100%."""
    perm = np.random.default_rng(C.SPLIT_SEED + 123).permutation(n)
    return np.sort(perm[: int(round(frac * n))])


# =============================================================================
# Extração de features — Enunciado, Seção 3.6 (UMA função para A, B, C e D)
# =============================================================================
@torch.no_grad()
def extrair(model, X, preprocess, device, batch_size=256, amp_dtype=None) -> np.ndarray:
    """Features (N, D) float32 de imagens originais uint8, com a transformação DETERMINÍSTICA.

    ``eval()`` sempre: para a linha A, o BatchNorm usa as estatísticas *default* e as
    features não dependem da composição do batch (Seção 2). O encoder fica congelado.
    """
    model.eval().to(device)
    feats = []
    for x in DataLoader(ArrayDataset(X), batch_size=batch_size, shuffle=False, num_workers=0):
        x = preprocess(x.to(device, non_blocking=True))
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            feats.append(model(x).float().cpu().numpy())
    out = np.concatenate(feats)
    if not np.isfinite(out).all():
        log.error("Features contêm NaN/Inf (%d valores)!", int((~np.isfinite(out)).sum()))
    return out


def salvar_features(path, F_tr, F_te) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, train=F_tr.astype(np.float32), test=F_te.astype(np.float32))
    tmp.replace(path)


def carregar_features(path):
    z = np.load(path)
    return z["train"], z["test"]


def extrair_treino_teste(model, preprocess=to_student, batch_size=256, amp_dtype=None):
    device = dispositivo()
    return (extrair(model, carregar_split("train")[0], preprocess, device, batch_size, amp_dtype),
            extrair(model, carregar_split("test")[0], preprocess, device, batch_size, amp_dtype))


# =============================================================================
# Sondas e diagnósticos — Enunciado, Seções 3.3, 3.6 e 3.7
# =============================================================================
def preprocessar(F_tr, F_te):
    """L2-normaliza e padroniza com o scaler ajustado SÓ no treino (Seção 3.6)."""
    F_tr, F_te = normalize(F_tr), normalize(F_te)
    scaler = StandardScaler().fit(F_tr)
    return scaler.transform(F_tr), scaler.transform(F_te)


def knn_k(y) -> int:
    """k = min(20, n_por_classe), com a menor classe do subconjunto. Regra fixa, não ajustada (Seção 3.6)."""
    return int(max(1, min(20, np.bincount(y).min())))


def _subamostra(X, y, n_max, seed):
    """Subamostragem estratificada para no máximo ``n_max`` exemplos (SVM RBF, Seção 3.6)."""
    if len(y) <= n_max:
        return X, y
    idx, _ = train_test_split(np.arange(len(y)), train_size=n_max, stratify=y, random_state=seed)
    return X[idx], y[idx]


def emb_std(F_) -> dict:
    """Média do std por dimensão dos vetores L2-normalizados; ~1/sqrt(d) se saudável, ~0 se colapsou."""
    std, ref = float(normalize(F_).std(axis=0).mean()), float(1.0 / np.sqrt(F_.shape[1]))
    return {"emb_std": std, "emb_std_ref": ref, "emb_std_ratio": std / ref}


def kmeans_scores(F_tr, F_te, y_te, n_clusters) -> dict:
    """k-means (k = nº de classes) no teste, pré-processado como nas sondas -> NMI e ARI (Seção 3.7)."""
    Z = StandardScaler().fit(normalize(F_tr)).transform(normalize(F_te))
    pred = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit_predict(Z)
    return {"nmi": float(normalized_mutual_info_score(y_te, pred)), "ari": float(adjusted_rand_score(y_te, pred))}


def checagem_sanidade(F_tr, y_tr, F_te, y_te, nome) -> dict:
    """k-NN (100% dos rótulos) + std dos embeddings + NMI do k-means.

    Seção 3.3 (sanidade do professor) e Seção 3.4 (checagem de colapso de B e C).
    Reprova se k-NN < 1,5 x acaso, razão do std < 0,1 ou NMI < 0,05.
    """
    n_cls = int(max(y_tr.max(), y_te.max()) + 1)
    Ztr, Zte = preprocessar(F_tr, F_te)
    knn = KNeighborsClassifier(n_neighbors=knn_k(y_tr), metric="cosine").fit(Ztr, y_tr)
    out = {"knn_acc": float(knn.score(Zte, y_te)), "chance": 1.0 / n_cls, **emb_std(F_te),
           **kmeans_scores(F_tr, F_te, y_te, n_cls)}
    problemas = []
    if out["knn_acc"] < 1.5 * out["chance"]:
        problemas.append("k-NN perto do acaso")
    if out["emb_std_ratio"] < 0.1:
        problemas.append("std dos embeddings ~ 0 (colapso)")
    if out["nmi"] < 0.05:
        problemas.append("NMI do k-means ~ 0")
    out["passed"], out["problems"] = not problemas, problemas
    (log.info if out["passed"] else log.error)(
        "[sanidade:%s] k-NN=%.4f (acaso=%.3f) | emb_std=%.4f (ref %.4f, razão %.2f) | NMI=%.4f ARI=%.4f -> %s",
        nome, out["knn_acc"], out["chance"], out["emb_std"], out["emb_std_ref"], out["emb_std_ratio"], out["nmi"],
        out["ari"], "OK" if out["passed"] else "REPROVADO: " + "; ".join(problemas))
    return out


def avaliar_encoder(F_tr, F_te, y_tr, y_te, subsets, hp) -> list[dict]:
    """As 3 sondas em cada (fração, sorteio), chamada de forma IDÊNTICA para todos os encoders (Seção 3).

    Mesmos subconjuntos, mesmo pré-processamento e mesmos hiperparâmetros congelados
    para todos. Em 100% os sorteios são iguais: k-NN e SVM linear são calculados uma
    vez e replicados; o RBF é recalculado por sorteio quando há subamostragem.
    """
    rows, cache_100 = [], {}
    for (frac, draw), idx in sorted(subsets.items()):
        Xtr, Xte = preprocessar(F_tr[idx], F_te)
        ytr, cheio = y_tr[idx], frac == 1.0

        k = knn_k(ytr)  # --- k-NN, cosseno
        if cheio and "knn" in cache_100:
            acc = cache_100["knn"]
        else:
            acc = KNeighborsClassifier(n_neighbors=k, metric="cosine").fit(Xtr, ytr).score(Xte, y_te)
            cache_100.update({"knn": acc} if cheio else {})
        rows.append(dict(fraction=frac, draw=draw, probe="knn", acc=float(acc), n_train=len(ytr), k=k))

        if cheio and "linear" in cache_100:  # --- SVM linear
            acc = cache_100["linear"]
        else:
            clf = LinearSVC(C=hp["linear_C"], max_iter=C.LINEAR_MAX_ITER, random_state=0)
            acc = clf.fit(Xtr, ytr).score(Xte, y_te)
            cache_100.update({"linear": acc} if cheio else {})
        rows.append(dict(fraction=frac, draw=draw, probe="linear_svm", acc=float(acc), n_train=len(ytr)))

        Xr, yr = _subamostra(Xtr, ytr, C.RBF_MAX_SAMPLES, seed=draw)  # --- SVM RBF (subamostrado)
        if cheio and len(ytr) <= C.RBF_MAX_SAMPLES and "rbf" in cache_100:
            acc = cache_100["rbf"]
        else:
            svc = SVC(kernel="rbf", C=hp["rbf_C"], gamma=hp["rbf_gamma_mult"] / Xtr.shape[1])
            acc = svc.fit(Xr, yr).score(Xte, y_te)
            cache_100.update({"rbf": acc} if cheio else {})
        rows.append(dict(fraction=frac, draw=draw, probe="rbf_svm", acc=float(acc), n_train=len(yr)))
    return rows


# =============================================================================
# Treino de B e C (UM laço) — Enunciado, Seções 3.4 e 3.5
# =============================================================================
def lr_at(step, total, warmup, base_lr) -> float:
    """Warm-up linear e depois cosseno até 0 (Seção 3.4: "cosine schedule")."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))


def otimizador(named_params, lr) -> torch.optim.Optimizer:
    """AdamW (Seção 3.4), sem weight decay em vieses e parâmetros de normalização."""
    decay = [p for _, p in named_params if p.ndim > 1]
    no_decay = [p for _, p in named_params if p.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": C.WEIGHT_DECAY},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.999))


def perda_vicreg(z1, z2, vicreg):
    """Linha B: ``VICRegLoss`` do lightly (λ=25, μ=25, ν=1), em fp32, + componentes para o log."""
    from lightly.loss.vicreg_loss import covariance_loss, invariance_loss, variance_loss

    z1, z2 = z1.float(), z2.float()
    loss = vicreg(z1, z2)
    with torch.no_grad():
        partes = {"invariance": invariance_loss(z1, z2).item(),
                  "variance": 0.5 * (variance_loss(z1) + variance_loss(z2)).item(),
                  "covariance": (covariance_loss(z1) + covariance_loss(z2)).item()}
    return loss, partes


def perda_destilacao(s, t):
    """Linha C: 1 - cos(projetor(aluno), professor), a perda padrão da Seção 3.5."""
    return 1.0 - F.cosine_similarity(s.float(), t.float(), dim=-1).mean()


def lr_escolhido(row: str) -> float:
    path = C.RESULTS / "tuning.json"
    if not path.exists():
        log.warning("tuning.json ausente: usando LR_DEFAULT=%g para %s", C.LR_DEFAULT, row)
        return C.LR_DEFAULT
    return float(ler_json(path)["chosen"][row])


def _entrada(views, linhas, k, device):
    """Views uint8 já aumentadas -> tensor normalizado do aluno em ``channels_last``."""
    x = torch.from_numpy(views[linhas, k]).to(device, non_blocking=True)
    return to_student(x).contiguous(memory_format=torch.channels_last)


def treinar_aluno(row, size, seed, data_frac=1.0, epochs=C.EPOCHS, lr=None, tag="", out_root=None,
                  checar_colapso=True) -> dict:
    """Treina o aluno na linha B (VICReg) ou C (destilação) com o MESMO laço e orçamento.

    Seção 3.4 ("same budget"): mesma arquitetura e inicialização, mesmas views,
    épocas, batch, passos, otimizador, agendamento e precisão em B e C. Só mudam a
    perda e o projetor. B usa 2 views diferentes por imagem; C usa 1 view, a MESMA
    que o professor viu (Seção 3.5), com a feature do professor lida do cache.
    """
    assert row in ("B", "C"), row
    device = dispositivo()
    lr = lr if lr is not None else lr_escolhido(row)
    nome = nome_execucao(row, size, seed, data_frac, tag)
    out_dir = (out_root or C.RESULTS / "runs") / nome
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    # ---- dados: views pré-geradas (memory-map) e, para C, as features do professor dessas views
    views = np.load(C.CACHE / "views.npy", mmap_mode="r")          # (N, K, 64, 64, 3) uint8
    sel = indices_do_pool(views.shape[0], data_frac)
    n, K = len(sel), views.shape[1]
    t_feats = None
    if row == "C":
        t_feats = torch.from_numpy(np.ascontiguousarray(np.load(C.CACHE / "teacher_view_feats.npy",
                                                                mmap_mode="r")[sel]))  # (n, K, 384) fp16
    steps_per_epoch = n // C.BATCH_SIZE                             # drop_last
    total, warmup = steps_per_epoch * epochs, steps_per_epoch * C.WARMUP_EPOCHS

    # ---- modelo (a ordem de construção afeta o RNG: aluno -> projetor -> objetivo)
    student = build_student(size, seed).to(device).to(memory_format=torch.channels_last)
    head = (vicreg_projector if row == "B" else distill_projector)(student.num_features).to(device)
    if row == "B":
        from lightly.loss import VICRegLoss
        vicreg = VICRegLoss()
    named = list(student.named_parameters()) + [(f"head.{k}", p) for k, p in head.named_parameters()]
    opt = otimizador(named, lr)
    log.info("[%s] aluno %s (m=%.2f, %d params, dim=%d) | projetor %d params | pool=%d (%.0f%%) | K=%d | "
             "batch=%d | passos/época=%d | épocas=%d | passos=%d | lr=%.2e | wd=%.3f | warm-up=%d passos",
             nome, size, C.STUDENT_SIZES[size], n_params(student), student.num_features, n_params(head), n,
             100 * data_frac, K, C.BATCH_SIZE, steps_per_epoch, epochs, total, lr, C.WEIGHT_DECAY, warmup)

    # ---- laço
    rng = np.random.default_rng(seed)
    history, step = [], 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for epoch in range(epochs):
        student.train()
        head.train()
        perm = rng.permutation(n)
        soma, t_ep = {"loss": 0.0, "feat_std": 0.0}, time.perf_counter()
        for it in range(steps_per_epoch):
            idx = np.sort(perm[it * C.BATCH_SIZE:(it + 1) * C.BATCH_SIZE])
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warmup, lr)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if row == "B":
                    k1 = rng.integers(0, K, size=len(idx))                   # duas views DIFERENTES
                    k2 = (k1 + rng.integers(1, K, size=len(idx))) % K
                    f = student(_entrada(views, sel[idx], k1, device))
                    f2 = student(_entrada(views, sel[idx], k2, device))
                    loss, partes = perda_vicreg(head(f), head(f2), vicreg)
                else:
                    kv = rng.integers(0, K, size=len(idx))                   # uma view, a mesma do professor
                    alvo = t_feats[torch.from_numpy(idx), torch.from_numpy(kv)].to(device, non_blocking=True)
                    f = student(_entrada(views, sel[idx], kv, device))
                    loss, partes = perda_destilacao(head(f), alvo), {}
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            if not torch.isfinite(loss):
                raise FloatingPointError(f"[{nome}] perda não finita na época {epoch + 1}, passo {it}")
            soma["loss"] += loss.item()
            for k, v in partes.items():
                soma[k] = soma.get(k, 0.0) + v
            with torch.no_grad():  # monitor barato de colapso: std por dimensão das features normalizadas
                soma["feat_std"] += F.normalize(f.float(), dim=1).std(dim=0).mean().item()

        rec = {"epoch": epoch + 1, "loss": soma.pop("loss") / steps_per_epoch, "lr_end": opt.param_groups[0]["lr"],
               "feat_std": soma.pop("feat_std") / steps_per_epoch, "seconds": time.perf_counter() - t_ep}
        rec.update({k: v / steps_per_epoch for k, v in soma.items()})
        history.append(rec)
        log.info("[%s] época %3d/%d | perda=%.4f%s | feat_std=%.4f (ref %.4f) | lr=%.2e | %.1fs", nome, epoch + 1,
                 epochs, rec["loss"], "".join(f" | {k}={v:.4f}" for k, v in rec.items() if k in partes),
                 rec["feat_std"], 1 / math.sqrt(student.num_features), rec["lr_end"], rec["seconds"])

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 1024**3 if device.type == "cuda" else 0.0
    log.info("[%s] concluído em %.1f min (%.4f GPU-h), pico de memória %.2f GB", nome, train_seconds / 60,
             train_seconds / 3600, peak_mem)

    # ---- Seção 3.4: "save a checkpoint at the end, and log the loss per epoch"
    tmp = out_dir / "checkpoint.tmp.pt"
    torch.save({"backbone": student.state_dict(), "head": head.state_dict(), "row": row, "size": size,
                "seed": seed, "data_frac": data_frac, "epochs": epochs, "lr": lr}, tmp)
    tmp.replace(out_dir / "checkpoint.pt")
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    summary = {"name": nome, "row": row, "size": size, "seed": seed, "data_frac": data_frac, "tag": tag,
               "epochs": epochs, "steps": total, "batch_size": C.BATCH_SIZE, "lr": lr, "n_pool": n, "n_views": K,
               "params": n_params(student), "feat_dim": student.num_features, "train_seconds": train_seconds,
               "train_gpu_hours": train_seconds / 3600, "peak_mem_gb": peak_mem, "final_loss": history[-1]["loss"]}

    # ---- Seção 3.4: "Check for collapse here" (k-NN + std + k-means nas features finais)
    if checar_colapso:
        F_tr, F_te = extrair_treino_teste(student)
        if not tag:
            salvar_features(C.FEATURES / f"{nome}.npz", F_tr, F_te)
        summary["collapse_check"] = checagem_sanidade(F_tr, carregar_split("train")[1], F_te,
                                                      carregar_split("test")[1], nome)
    salvar_json(summary, out_dir / "summary.json")  # por último: marca a execução como concluída
    return summary


# =============================================================================
# Passo 1 — Benchmark — Enunciado, Seção 3.9 ("Measure throughput first") e 3.8
# =============================================================================
def _vazao_passo(row, size, device, iters=20) -> float:
    """(ii) imagens/s de um passo completo (fwd+bwd+AdamW, bf16, channels_last) com tensores aleatórios."""
    from lightly.loss import VICRegLoss

    student = build_student(size, 0).to(device).to(memory_format=torch.channels_last)
    head = (vicreg_projector if row == "B" else distill_projector)(student.num_features).to(device)
    opt = torch.optim.AdamW(list(student.parameters()) + list(head.parameters()), lr=1e-3)
    x1 = torch.randn(C.BATCH_SIZE, 3, C.IMG_SIZE, C.IMG_SIZE, device=device).contiguous(
        memory_format=torch.channels_last)
    x2, t = torch.randn_like(x1), torch.randn(C.BATCH_SIZE, C.TEACHER_DIM, device=device)
    vicreg = VICRegLoss()

    def passo():
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if row == "B":
                loss, _ = perda_vicreg(head(student(x1)), head(student(x2)), vicreg)
            else:
                loss = perda_destilacao(head(student(x1)), t)
        opt.zero_grad()
        loss.backward()
        opt.step()

    for _ in range(5):
        passo()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        passo()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return C.BATCH_SIZE * iters / (time.perf_counter() - t0)


def passo_1_benchmark() -> None:
    path = C.RESULTS / "benchmark.json"
    if path.exists():
        log.info("Passo 1: benchmark.json já existe — pulando.")
        return
    device = dispositivo()
    res = {"hardware": descrever_hardware(), "batch_size": C.BATCH_SIZE,
           "precision": "bf16 (alunos), fp16 (professor)"}
    log.info("Hardware: %s", res["hardware"])

    # (i) DataLoader com o aumento do lightly: descarta o 1º batch e cronometra os seguintes
    loader = DataLoader(_ViewDataset(), batch_size=C.BATCH_SIZE, shuffle=True, num_workers=C.NUM_WORKERS)
    it, n_batches = iter(loader), min(10, len(loader) - 1)
    next(it)
    t0, n = time.perf_counter(), 0
    for _ in range(n_batches):
        n += len(next(it))
    res["loader_imgs_per_s"] = n / (time.perf_counter() - t0)
    log.info("(i) DataLoader + aumento (%d workers): %.0f img/s", C.NUM_WORKERS, res["loader_imgs_per_s"])

    # (ii) passo de treino de B e de C para cada tamanho
    res["step_imgs_per_s"] = {}
    for size in C.STUDENT_SIZES:
        for row in ("B", "C"):
            res["step_imgs_per_s"][f"{row}_{size}"] = v = _vazao_passo(row, size, device)
            log.info("(ii) passo de treino %s/%s: %.0f img/s", row, size, v)

    # (iii) professor a 224 px em fp16 + parâmetros, FLOPs e latência de cada encoder (Seções 2.1 e 3.8)
    res["encoders"] = {f"student_{s}": custo_encoder(build_student(s, 0), C.IMG_SIZE, device) for s in C.STUDENT_SIZES}
    res["encoders"]["teacher"] = custo_encoder(build_teacher(), C.TEACHER_RES, device)
    res["teacher_imgs_per_s"] = res["encoders"]["teacher"]["latency_gpu"]["imgs_per_s"]
    log.info("(iii) forward do professor @%dpx fp16: %.0f img/s", C.TEACHER_RES, res["teacher_imgs_per_s"])

    # projeção do tempo do estudo inteiro (para escolher o pool e as épocas)
    n_pool = carregar_split("unlabeled")[0].shape[0]
    proj = {"view_generation_min": n_pool * C.N_VIEWS / res["loader_imgs_per_s"] / 60,
            "teacher_cache_min": n_pool * C.N_VIEWS / res["teacher_imgs_per_s"] / 60}
    total = proj["view_generation_min"] + proj["teacher_cache_min"]
    for size, seeds in C.SEEDS.items():
        for row in ("B", "C"):
            um = n_pool * C.EPOCHS / res["step_imgs_per_s"][f"{row}_{size}"] / 60
            proj[f"one_run_{row}_{size}_min"] = um
            total += um * len(seeds) * (1 + sum(C.ABLATION_DATA_FRACTIONS))
    proj["total_training_hours_estimate"] = total / 60
    res["projection"] = proj
    log.info("Projeção (min): %s", {k: round(v, 1) for k, v in proj.items()})
    salvar_json(res, path)


# =============================================================================
# Passo 2 — Professor: linha D, sanidade e cache — Enunciado, Seções 3.3 e 3.9
# =============================================================================
def passo_2_professor() -> None:
    device = dispositivo()
    feats_path, sanity_path = C.FEATURES / "D_teacher.npz", C.RESULTS / "teacher_sanity.json"
    teacher = None
    if feats_path.exists() and sanity_path.exists():
        log.info("Passo 2: features do professor e teacher_sanity.json já existem — pulando a linha D.")
    else:
        teacher = build_teacher().to(device)
        t0 = time.perf_counter()
        F_tr, F_te = extrair_treino_teste(teacher, to_teacher, batch_size=128, amp_dtype=torch.float16)
        eval_seconds = time.perf_counter() - t0
        salvar_features(feats_path, F_tr, F_te)
        sanity = checagem_sanidade(F_tr, carregar_split("train")[1], F_te, carregar_split("test")[1], "teacher")
        sanity.update(checkpoint=C.TEACHER_NAME, params=n_params(teacher), feat_dim=int(F_tr.shape[1]),
                      pooling="CLS token (timm global_pool='token')", input_res=C.TEACHER_RES,
                      eval_seconds=eval_seconds)
        salvar_json(sanity, sanity_path)
    sanity = ler_json(sanity_path)
    if not sanity["passed"] and not C.RAPIDO:  # Seção 3.3: um professor quebrado invalida tudo
        raise RuntimeError(f"Professor reprovado na checagem de sanidade: {sanity['problems']}")

    out = C.CACHE / "teacher_view_feats.npy"
    if out.exists():
        log.info("Passo 2: teacher_view_feats.npy já existe — pulando o cache.")
        return
    teacher = teacher or build_teacher().to(device)
    views = np.load(C.CACHE / "views.npy", mmap_mode="r")
    n, K = views.shape[:2]
    tmp = out.with_suffix(".tmp.npy")
    feats = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, K, C.TEACHER_DIM))
    log.info("Cache do professor: %d imagens x %d views a %d px (fp16)...", n, K, C.TEACHER_RES)
    t0 = time.perf_counter()
    with torch.no_grad():  # professor em eval(), sem gradiente e em fp16 (Seções 3.5 e 3.9)
        for start in range(0, n, 128):
            chunk = torch.from_numpy(np.ascontiguousarray(views[start:start + 128]))  # (b, K, H, W, 3)
            b = chunk.shape[0]
            x = to_teacher(chunk.reshape(b * K, *chunk.shape[2:]).to(device))
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                f = teacher(x)
            feats[start:start + b] = f.float().reshape(b, K, -1).cpu().numpy().astype(np.float16)
    cache_seconds = time.perf_counter() - t0
    feats.flush()
    del feats
    tmp.replace(out)
    # Seção 3.4: as GPU-h do professor durante a destilação são cobradas de C
    cost = {"teacher_cache_seconds": cache_seconds, "teacher_cache_gpu_hours": cache_seconds / 3600,
            "teacher_eval_seconds": sanity["eval_seconds"], "n_images": n, "n_views": K,
            "teacher_imgs_per_s": n * K / cache_seconds,
            "teacher_pretrain_gpu_hours_published": C.TEACHER_PRETRAIN_GPU_HOURS}
    salvar_json(cost, C.RESULTS / "teacher_cost.json")
    log.info("Custo do professor: %s", cost)


# =============================================================================
# Passo 3 — Ajuste simétrico de lr — Enunciado, Seção 3.6 (último parágrafo)
# =============================================================================
def _knn_validacao(model) -> float:
    """k-NN treinado em 80% do treino rotulado e medido nos outros 20%. O teste nunca é usado."""
    X, y = carregar_split("train")
    F_ = extrair(model, X, to_student, dispositivo())
    i_tr, i_va = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=0)
    Ztr, Zva = preprocessar(F_[i_tr], F_[i_va])
    return float(KNeighborsClassifier(knn_k(y[i_tr]), metric="cosine").fit(Ztr, y[i_tr]).score(Zva, y[i_va]))


def passo_3_ajuste_lr() -> None:
    """A MESMA grade, o mesmo protocolo e o mesmo critério para B e para C (mesmo esforço de ajuste)."""
    path = C.RESULTS / "tuning.json"
    if path.exists():
        log.info("Passo 3: tuning.json já existe — lr escolhidos: %s", ler_json(path)["chosen"])
        return
    out_root, val = C.RESULTS / "tuning", {"B": {}, "C": {}}
    for row in ("B", "C"):
        for lr in C.LR_GRID:
            tag = f"tune_lr{lr:g}"
            pasta = out_root / nome_execucao(row, "small", 0, tag=tag)
            if not (pasta / "summary.json").exists():
                treinar_aluno(row, "small", 0, epochs=C.TUNE_EPOCHS, lr=lr, tag=tag, out_root=out_root,
                              checar_colapso=False)
            val[row][f"{lr:g}"] = acc = _knn_validacao(aluno_de_checkpoint("small", 0, pasta / "checkpoint.pt"))
            log.info("[ajuste] %s lr=%g (%d épocas): k-NN de validação = %.4f", row, lr, C.TUNE_EPOCHS, acc)
    chosen = {row: float(max(r, key=r.get)) for row, r in val.items()}  # empate: o primeiro da grade
    salvar_json({"grid": C.LR_GRID, "epochs": C.TUNE_EPOCHS, "val_knn": val, "chosen": chosen}, path)
    log.info("[ajuste] lr escolhidos: B=%g C=%g", chosen["B"], chosen["C"])


# =============================================================================
# Passo 4 — Treinos B e C: estudo principal + ablação — Enunciado, Seções 3.4, 3.5 e 5
# =============================================================================
def passo_4_treinos() -> None:
    """10 treinos principais + 10 da ablação (50% do pool). Alterna B e C por semente."""
    plano = [(1.0, size, seed, row) for size in C.SEEDS for seed in C.SEEDS[size] for row in ("B", "C")]
    plano += [(f, size, seed, row) for f in C.ABLATION_DATA_FRACTIONS
              for size in C.SEEDS for seed in C.SEEDS[size] for row in ("B", "C")]
    for i, (frac, size, seed, row) in enumerate(plano, 1):
        nome = nome_execucao(row, size, seed, frac)
        if (C.RESULTS / "runs" / nome / "summary.json").exists():
            log.info("Passo 4 (%d/%d): %s já concluída — pulando.", i, len(plano), nome)
            continue
        log.info("Passo 4 (%d/%d): iniciando %s", i, len(plano), nome)
        treinar_aluno(row, size, seed, data_frac=frac)


# =============================================================================
# Encoders do estudo e suas features
# =============================================================================
def encoders_do_estudo() -> list[dict]:
    """A, B e C por tamanho e semente (B e C também na ablação) + D."""
    encs = []
    for size, seeds in C.SEEDS.items():
        for seed in seeds:
            encs.append({"row": "A", "size": size, "seed": seed, "data_frac": 1.0})
            for row in ("B", "C"):
                encs += [{"row": row, "size": size, "seed": seed, "data_frac": f}
                         for f in [1.0] + C.ABLATION_DATA_FRACTIONS]
    encs.append({"row": "D", "size": "teacher", "seed": -1, "data_frac": 1.0})
    return encs


def nome_encoder(e: dict) -> str:
    if e["row"] == "D":
        return "D_teacher"
    if e["row"] == "A":
        return f"A_{e['size']}_seed{e['seed']}"
    return nome_execucao(e["row"], e["size"], e["seed"], e["data_frac"])


def features_do_encoder(e: dict):
    """Features cacheadas (treino, teste); extrai de novo a partir do checkpoint se preciso."""
    path = C.FEATURES / f"{nome_encoder(e)}.npz"
    if not path.exists():
        if e["row"] == "A":
            # Linha A (Seção 2): rede aleatória SEM treino; extrair() a põe em eval(), então o
            # BatchNorm usa as estatísticas default (média 0, variância 1), como o enunciado pede.
            model = build_student(e["size"], e["seed"])
        elif e["row"] in ("B", "C") and (ckpt := C.RESULTS / "runs" / nome_encoder(e) / "checkpoint.pt").exists():
            model = aluno_de_checkpoint(e["size"], e["seed"], ckpt)
        else:
            log.warning("Sem features nem checkpoint para %s — encoder ignorado.", nome_encoder(e))
            return None
        salvar_features(path, *extrair_treino_teste(model))
        log.info("Features extraídas: %s", nome_encoder(e))
    return carregar_features(path)


# =============================================================================
# Passo 5 — Linha A — Enunciado, Seção 2 (nota sobre A)
# =============================================================================
def passo_5_linha_A() -> None:
    for e in encoders_do_estudo():
        if e["row"] == "A":
            features_do_encoder(e)


# =============================================================================
# Passo 6 — Hiperparâmetros das SVMs, escolhidos UMA vez — Enunciado, Seção 3.6
# =============================================================================
def passo_6_hiperparametros_svm() -> None:
    """CV de 3 folds no TREINO (nunca no teste), em B small semente 0 a 100%; depois congelados."""
    path = C.RESULTS / "probe_hparams.json"
    if path.exists():
        log.info("Passo 6: hiperparâmetros das SVMs já congelados: %s", ler_json(path))
        return
    ref = {"row": "B", "size": "small", "seed": C.SEEDS["small"][0], "data_frac": 1.0}
    F_tr, _ = features_do_encoder(ref)
    _, y = carregar_split("train")
    X = StandardScaler().fit_transform(normalize(F_tr))
    d = X.shape[1]
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    lin = GridSearchCV(LinearSVC(max_iter=C.LINEAR_MAX_ITER, random_state=0), {"C": C.LINEAR_C_GRID}, cv=cv,
                       n_jobs=-1).fit(X, y)
    Xs, ys = _subamostra(X, y, C.RBF_MAX_SAMPLES, seed=0)
    rbf = GridSearchCV(SVC(kernel="rbf"), {"C": C.RBF_C_GRID, "gamma": [m / d for m in C.RBF_GAMMA_MULT_GRID]},
                       cv=cv, n_jobs=-1).fit(Xs, ys)
    hp = {"linear_C": float(lin.best_params_["C"]), "rbf_C": float(rbf.best_params_["C"]),
          "rbf_gamma_mult": float(rbf.best_params_["gamma"] * d), "cv_linear_acc": float(lin.best_score_),
          "cv_rbf_acc": float(rbf.best_score_), "reference_encoder": nome_encoder(ref)}
    if hp["linear_C"] in (C.LINEAR_C_GRID[0], C.LINEAR_C_GRID[-1]):
        log.warning("C linear ótimo (%s) está na borda da grade %s", hp["linear_C"], C.LINEAR_C_GRID)
    if hp["rbf_C"] in (C.RBF_C_GRID[0], C.RBF_C_GRID[-1]):
        log.warning("C RBF ótimo (%s) está na borda da grade %s", hp["rbf_C"], C.RBF_C_GRID)
    log.info("Hiperparâmetros das sondas CONGELADOS: %s", hp)
    salvar_json(hp, path)


# =============================================================================
# Passo 7 — Sondas e diagnósticos para TODOS os encoders — Enunciado, Seções 3.6 e 3.7
# =============================================================================
def tsne_2d(F_tr, F_te, idx) -> np.ndarray:
    """t-SNE 2-D com os MESMOS parâmetros para todos os encoders (Seção 3.7)."""
    Z = StandardScaler().fit(normalize(F_tr)).transform(normalize(F_te[idx]))
    return TSNE(n_components=2, perplexity=30, init="pca", random_state=0).fit_transform(Z)


def passo_7_sondas_e_diagnosticos() -> None:
    hp, subsets = ler_json(C.RESULTS / "probe_hparams.json"), carregar_subconjuntos()
    _, y_tr = carregar_split("train")
    _, y_te = carregar_split("test")
    pdir = C.RESULTS / "probes"
    pdir.mkdir(parents=True, exist_ok=True)
    feitos = []
    for e in encoders_do_estudo():
        nome, out = nome_encoder(e), pdir / f"{nome_encoder(e)}.json"
        if not out.exists():
            feats = features_do_encoder(e)
            if feats is None:
                continue
            F_tr, F_te = feats
            rows = avaliar_encoder(F_tr, F_te, y_tr, y_te, subsets, hp)
            diag = {**kmeans_scores(F_tr, F_te, y_te, int(y_te.max() + 1)), **emb_std(F_te)}
            salvar_json({"encoder": e, "name": nome, "feat_dim": int(F_tr.shape[1]), "probes": rows, "diag": diag},
                        out)
            lin = {r["fraction"]: r["acc"] for r in rows if r["probe"] == "linear_svm" and r["draw"] == 0}
            log.info("Passo 7: %-24s dim=%3d | SVM linear (draw 0): %s | NMI=%.3f ARI=%.3f", nome, F_tr.shape[1],
                     " ".join(f"{f:g}->{a:.3f}" for f, a in sorted(lin.items())), diag["nmi"], diag["ari"])
        feitos.append(e)

    # consolida em CSVs (Seção 3.8: uma linha por encoder x fração x sonda)
    probe_rows, diag_rows = [], []
    for e in feitos:
        res = ler_json(pdir / f"{nome_encoder(e)}.json")
        base = {"encoder": nome_encoder(e), **e, "feat_dim": res["feat_dim"]}
        probe_rows += [{**base, **r} for r in res["probes"]]
        diag_rows.append({**base, **res["diag"]})
    pd.DataFrame(probe_rows).to_csv(C.RESULTS / "probe_results.csv", index=False)
    pd.DataFrame(diag_rows).to_csv(C.RESULTS / "diagnostics.csv", index=False)
    log.info("probe_results.csv (%d linhas) e diagnostics.csv (%d linhas) salvos.", len(probe_rows), len(diag_rows))

    # t-SNE: subconjunto fixo do teste, igual para todos; A, B, C (1ª semente) e D
    out = C.RESULTS / "tsne.npz"
    if out.exists():
        log.info("Passo 7: tsne.npz já existe — pulando.")
        return
    idx = np.sort(np.random.default_rng(0).choice(len(y_te), min(C.TSNE_MAX_POINTS, len(y_te)), replace=False))
    arrays = {"idx": idx, "labels": y_te[idx]}
    encs = [{"row": r, "size": s, "seed": seeds[0], "data_frac": 1.0} for s, seeds in C.SEEDS.items() for r in "ABC"]
    for e in encs + [{"row": "D", "size": "teacher", "seed": -1, "data_frac": 1.0}]:
        feats = features_do_encoder(e)
        if feats is not None:
            arrays[nome_encoder(e)] = tsne_2d(*feats, idx)
            log.info("t-SNE: %s", nome_encoder(e))
    np.savez(out, **arrays)


def main() -> None:
    iniciar_log()
    log.info("Hardware: %s", descrever_hardware())
    log.info("Configuração: %s", {k: v for k, v in vars(C).items() if k.isupper()})
    passo_1_benchmark()
    passo_2_professor()
    passo_3_ajuste_lr()
    passo_4_treinos()
    passo_5_linha_A()
    passo_6_hiperparametros_svm()
    passo_7_sondas_e_diagnosticos()
    log.info("treino.py concluído. Próximo: python -m src.resultados")


if __name__ == "__main__":
    main()
