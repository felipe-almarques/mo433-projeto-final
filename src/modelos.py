"""Modelos: aluno (projeto próprio), professor congelado, projetores e custo dos encoders.

Enunciado, Seções 2.1 (projeto do aluno), 3.2 (encoder como extrator de features),
3.3 (professor), 3.5 (projetor da destilação) e 3.8 (parâmetros, FLOPs e latência).

Aluno — ``StudentNet`` (Seção 2.1, "graded on its justification")
-----------------------------------------------------------------
Rede convolucional residual pequena, sem cabeça de classificação: o ``forward``
devolve o vetor de features após *global average pooling*.

* **Blocos**: residuais "básicos" (conv3x3-BN-ReLU-conv3x3-BN + atalho). Os
  atalhos residuais tornam o treino estável a partir de inicialização aleatória
  sob dois objetivos muito diferentes (VICReg e destilação por cosseno). Convs
  densas 3x3 foram preferidas a depthwise-separáveis porque, em GPU, estas são
  limitadas por memória e não seriam mais rápidas no relógio para larguras tão
  pequenas.
* **Profundidade**: 4 estágios x 2 blocos (8 blocos, 17 camadas conv + atalhos),
  o mesmo "esqueleto" de uma ResNet-18, para que a profundidade não seja o fator
  limitante e só a largura varie entre os tamanhos.
* **Stem**: uma única conv 3x3 com stride 2, **sem max-pool**. O stem do ImageNet
  (7x7/stride 2 + max-pool, redução 4x) destruiria detalhes em imagens de 64 px
  (Seção 4.3); a conv 3x3/2 reduz só 2x.
* **Downsampling**: conv 3x3 com stride 2 no primeiro bloco dos estágios 2–4
  (atalho 1x1/2 + BN). Mapa final = entrada/16 = 4x4 a 64 px — ainda há
  resolução espacial antes do pooling.
* **Normalização / ativação**: BatchNorm + ReLU, a combinação mais simples e
  testada para convnets treinadas com VICReg e com destilação.
* **Regra de escala única**: multiplicador de largura ``m`` aplicado às larguras
  base (32, 64, 128, 256), arredondadas a múltiplos de 8. Profundidade, stem,
  normalização e ativação NÃO mudam entre tamanhos, logo a comparação entre
  tamanhos não é confundida por outras mudanças.
  - small (m=0,5): larguras 16-32-64-128, dim. de feature 128 (~0,70 M parâmetros)
  - large (m=1,5): larguras 48-96-192-384, dim. de feature 384 (~6,28 M parâmetros)
* **Inicialização**: Kaiming (fan_out, ReLU) nas convs, BN com peso 1 e viés 0,
  sem zero-init nos ramos residuais. A mesma função inicializa A, B e C (para
  uma mesma semente, B e C partem exatamente dos mesmos pesos que A).
"""

import logging
import time

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

import src.config as C

log = logging.getLogger("modelos")

BASE_WIDTHS = (32, 64, 128, 256)
DEPTHS = (2, 2, 2, 2)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# =============================================================================
# Aluno — Enunciado, Seção 2.1
# =============================================================================
def _round8(x: float) -> int:
    """Arredonda uma largura para o múltiplo de 8 mais próximo (eficiência em GPU)."""
    return max(8, int(round(x / 8)) * 8)


class BasicBlock(nn.Module):
    """Bloco residual: conv3x3(stride)-BN-ReLU-conv3x3-BN + atalho, seguido de ReLU."""

    def __init__(self, c_in: int, c_out: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.ReLU(inplace=True)
        # Atalho de projeção apenas quando a forma muda (downsampling ou nova largura).
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class StudentNet(nn.Module):
    """Família de alunos parametrizada só pelo multiplicador de largura (ver docstring do módulo)."""

    def __init__(self, width_mult: float):
        super().__init__()
        widths = [_round8(w * width_mult) for w in BASE_WIDTHS]
        self.widths, self.width_mult = widths, width_mult
        # Stem 3x3/2 sem max-pool: adaptado a 64 px (Seção 4.3).
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, stride=2, padding=1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        stages, c_in = [], widths[0]
        for i, (w, d) in enumerate(zip(widths, DEPTHS)):
            blocks = []
            for j in range(d):
                blocks.append(BasicBlock(c_in, w, stride=2 if (i > 0 and j == 0) else 1))
                c_in = w
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.num_features = widths[-1]
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # Seção 3.2: pooling global e SEM cabeça — o forward devolve o vetor de features.
        return torch.flatten(self.pool(self.stages(self.stem(x))), 1)


def build_student(size: str, seed: int) -> StudentNet:
    """Aluno ``size`` com pesos iniciais dados só por ``seed``.

    Seção 2.1 ("same architecture, initialization ... in B and C"): A, B e C com a
    mesma semente partem dos mesmos pesos. O estado do RNG global é restaurado, então
    construir o aluno não consome o RNG do treino.
    """
    estado = torch.random.get_rng_state()
    torch.manual_seed(10_000 + seed)
    model = StudentNet(C.STUDENT_SIZES[size])
    torch.random.set_rng_state(estado)
    return model


def aluno_de_checkpoint(size: str, seed: int, path) -> StudentNet:
    """Reconstrói o backbone de um treino salvo (o projetor é descartado, Seção 3.5)."""
    model = build_student(size, seed)
    model.load_state_dict(torch.load(path, map_location="cpu")["backbone"])
    return model


# =============================================================================
# Professor (linha D) — Enunciado, Seção 3.3
# =============================================================================
def build_teacher() -> nn.Module:
    """ViT-S/16 DINO público do ``timm``, congelado e em ``eval()``.

    ``vit_small_patch16_224.dino`` = checkpoint oficial ``dino_deitsmall16`` (Caron et
    al., 2021), pré-treinado sem rótulos no ImageNet-1k. Com ``num_classes=0`` o timm
    devolve o **token CLS** (dimensão 384) — a feature das avaliações k-NN/linear do
    DINO; é o pooling declarado no relatório (Seção 3.2).
    """
    import timm

    teacher = timm.create_model(C.TEACHER_NAME, pretrained=True, num_classes=0)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    log.info("Professor %s: %d parâmetros, dim=%d, pooling=%s", C.TEACHER_NAME, n_params(teacher),
             teacher.num_features, getattr(teacher, "global_pool", "?"))
    return teacher


# =============================================================================
# Projetores (descartados após o treino) — Enunciado, Seções 3.4 e 3.5
# =============================================================================
def vicreg_projector(in_dim: int) -> nn.Module:
    """Expansor do VICReg (3 camadas lineares, BN + ReLU), do ``lightly`` (Seção 3.4)."""
    from lightly.models.modules.heads import VICRegProjectionHead

    return VICRegProjectionHead(input_dim=in_dim, hidden_dim=C.VICREG_HIDDEN, output_dim=C.VICREG_OUT, num_layers=3)


def distill_projector(in_dim: int) -> nn.Module:
    """Projetor da destilação, exatamente o da Seção 3.5 (Linear-BN-GELU-Linear)."""
    return nn.Sequential(nn.Linear(in_dim, C.DISTILL_HIDDEN), nn.BatchNorm1d(C.DISTILL_HIDDEN), nn.GELU(),
                         nn.Linear(C.DISTILL_HIDDEN, C.TEACHER_DIM))


# =============================================================================
# Custo dos encoders — Enunciado, Seções 2.1, 3.8 e 6.2
# =============================================================================
def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def _latencia(model, res, device, batch, amp, iters):
    """Latência média após ``WARMUP_ITERS`` iterações de aquecimento (Seção 3.8)."""
    model.eval().to(device)
    x = torch.randn(batch, 3, res, res, device=device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
        for _ in range(C.WARMUP_ITERS):
            model(x)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        _sync(device)
    dt = (time.perf_counter() - t0) / iters
    return {"ms_per_batch": dt * 1000, "ms_per_image": dt * 1000 / batch, "imgs_per_s": batch / dt}


def custo_encoder(model: nn.Module, res: int, device: torch.device) -> dict:
    """Parâmetros, GFLOPs de UMA imagem e latência (GPU b256 fp16; CPU b1 fp32)."""
    model.eval().to(device)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(torch.randn(1, 3, res, res, device=device))
    out = {"params": n_params(model), "input_res": res, "feat_dim": int(model.num_features),
           "gflops": fc.get_total_flops() / 1e9}
    if hasattr(model, "widths"):
        out["widths"] = model.widths
    out["latency_gpu"] = _latencia(model, res, device, C.LATENCY_BATCH_GPU, amp=True, iters=C.TIMED_ITERS)
    out["latency_cpu"] = _latencia(model.to("cpu"), res, torch.device("cpu"), C.LATENCY_BATCH_CPU, amp=False,
                                   iters=C.TIMED_ITERS_CPU)
    model.to(device)
    log.info("params=%.2fM | %.3f GFLOPs/img @%dpx | dim=%d | GPU b%d fp16: %.4f ms/img | CPU b1: %.2f ms",
             out["params"] / 1e6, out["gflops"], res, out["feat_dim"], C.LATENCY_BATCH_GPU,
             out["latency_gpu"]["ms_per_image"], out["latency_cpu"]["ms_per_batch"])
    return out
