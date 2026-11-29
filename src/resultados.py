"""Resultados: tabelas, figuras e ``summary.md`` — Enunciado, Seções 3.8, 5 e 6.

Uso: ``python -m src.resultados`` (da raiz do repositório). SÓ lê os CSV/JSON gerados por ``treino.py``: não
treina nem extrai nada (refazer as figuras leva segundos e não usa GPU).

Estatística (por linha, tamanho, fração do pool, fração de rótulos e sonda):

* ``per-seed`` = média sobre os sorteios de subconjunto rotulado;
* ``mean``     = média das per-seed;
* ``std_seed`` = desvio-padrão (ddof=1) entre as per-seed;
* ``std_all``  = desvio-padrão sobre TODAS as execuções (semente x sorteio), que
  inclui a variância de *quais* imagens foram rotuladas (Seção 2).

Lacuna C − B: ``gap = mean_C − mean_B``, ``spread = sqrt(std_all_B² + std_all_C²)``;
só é *conclusiva* se ``|gap| > spread`` (Seção 2: "Treat differences smaller than the
seed-to-seed spread as inconclusive").
"""

import glob
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import src.config as C  # noqa: E402
from src.dados import iniciar_log, ler_json  # noqa: E402

log = logging.getLogger("resultados")

# ---------------------------------------------------------------------- estilo
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ROW_COLOR = {"A": "#8f8d87", "B": "#2a78d6", "C": "#eb6834", "D": "#1baf7a"}
ROW_LABEL = {"A": "A: aleatório", "B": "B: VICReg direto", "C": "C: destilado", "D": "D: professor ViT-S/16"}
SIZE_STYLE = {"small": ("-", "o"), "large": ("--", "s")}
CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
                "#52514e", "#b5b3ad"]
CLASS_MARKERS = ["o"] * 8 + ["^", "v"]  # classes 9-10 (neutras) ganham marcador próprio
PROBE_LABEL = {"knn": "k-NN", "linear_svm": "SVM linear", "rbf_svm": "SVM RBF"}
# Ordem das classes do torchvision (usada se cache/classes.txt não existir nesta máquina)
EUROSAT_CLASSES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial", "Pasture",
                   "PermanentCrop", "Residential", "River", "SeaLake"]


def _estilo() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "lines.linewidth": 2,
        "legend.frameon": False})


def _ler(path: Path, padrao=None):
    return ler_json(path) if path.exists() else (padrao if padrao is not None else {})


# =============================================================================
# Agregação — Enunciado, Seções 2 e 3.8 (média ± desvio sobre sementes e sorteios)
# =============================================================================
def agregar(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["row", "size", "data_frac", "fraction", "probe"]
    per_seed = df.groupby(keys + ["seed"], as_index=False)["acc"].mean()
    a = per_seed.groupby(keys).agg(mean=("acc", "mean"), std_seed=("acc", "std"), n_seeds=("acc", "size"))
    b = df.groupby(keys).agg(std_all=("acc", "std"), n_runs=("acc", "size"))
    return a.join(b).reset_index().fillna({"std_seed": 0.0, "std_all": 0.0})


def tabela_lacunas(agg: pd.DataFrame) -> pd.DataFrame:
    """Lacuna C − B com spread e veredito (Seção 6.1)."""
    keys = ["size", "data_frac", "fraction", "probe"]
    cols = ["mean", "std_all", "std_seed"]
    lado = {r: agg[agg.row == r].set_index(keys)[cols].add_suffix(f"_{r}") for r in ("B", "C")}
    j = lado["B"].join(lado["C"], how="inner")
    j["gap_C_minus_B"] = j.mean_C - j.mean_B
    j["spread"] = np.sqrt(j.std_all_B ** 2 + j.std_all_C ** 2)
    j["spread_seed"] = np.sqrt(j.std_seed_B ** 2 + j.std_seed_C ** 2)
    j["conclusive"] = j.gap_C_minus_B.abs() > j.spread
    j["verdict"] = np.where(~j.conclusive, "inconclusivo", np.where(j.gap_C_minus_B > 0, "C > B", "B > C"))
    return j.reset_index()


def _pm(m, s) -> str:
    return f"{100 * m:.1f} ± {100 * s:.1f}"


def _md(df: pd.DataFrame) -> str:
    """DataFrame -> tabela Markdown (sem depender do pacote ``tabulate``)."""
    cols = list(df.columns)
    linhas = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    linhas += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    return "\n".join(linhas)


# =============================================================================
# Figuras
# =============================================================================
def fig_eficiencia_rotulos(agg, path, probe="linear_svm", ax=None) -> None:
    """Figura principal (Seção 3.8): x = fração de rótulos (log), y = acurácia, uma linha por encoder."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7, 4.6))
    sub = agg[(agg.probe == probe) & (agg.data_frac == 1.0)]
    for row in ("A", "B", "C"):
        for size, (ls, mk) in SIZE_STYLE.items():
            s = sub[(sub.row == row) & (sub["size"] == size)].sort_values("fraction")
            if not s.empty:
                ax.errorbar(s.fraction, 100 * s["mean"], yerr=100 * s.std_all, color=ROW_COLOR[row], ls=ls,
                            marker=mk, ms=6, capsize=3, label=f"{ROW_LABEL[row]} ({size})")
    d = sub[sub.row == "D"].sort_values("fraction")
    if not d.empty:
        ax.errorbar(d.fraction, 100 * d["mean"], yerr=100 * d.std_all, color=ROW_COLOR["D"], marker="D", ms=6,
                    capsize=3, label=ROW_LABEL["D"])
    ax.set_xscale("log")
    ax.set_xticks([0.01, 0.1, 0.5, 1.0], ["1%", "10%", "50%", "100%"])
    ax.set_xlabel("fração do treino rotulado (escala log)")
    ax.set_ylabel(f"acurácia no teste, {PROBE_LABEL[probe]} (%)")
    ax.set_title(f"Eficiência de rótulos — {PROBE_LABEL[probe]}", loc="left")
    if own:
        ax.legend(fontsize=8, loc="lower right", ncol=2)
        fig.tight_layout()
        fig.savefig(path, dpi=160)
        plt.close(fig)


def fig_todas_sondas(agg, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, probe in zip(axes, ("knn", "linear_svm", "rbf_svm")):
        fig_eficiencia_rotulos(agg, path, probe, ax=ax)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_lacuna_vs_params(gaps, params, path) -> None:
    """C − B (SVM linear) vs nº de parâmetros do aluno, uma linha por fração de rótulos (Seção 6.5)."""
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    g = gaps[(gaps.probe == "linear_svm") & (gaps.data_frac == 1.0)]
    for color, (frac, s) in zip(["#2a78d6", "#eb6834", "#1baf7a", "#eda100"], g.groupby("fraction")):
        s = s.assign(p=s["size"].map(params)).sort_values("p")
        ax.errorbar(s.p, 100 * s.gap_C_minus_B, yerr=100 * s.spread, color=color, marker="o", ms=7, capsize=4,
                    label=f"{int(round(frac * 100))}% rótulos")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xscale("log")
    ps = sorted(params.values())
    ax.set_xticks(ps, [f"{p / 1e6:.2f} M" for p in ps])
    ax.minorticks_off()
    ax.set_xlim(ps[0] / 1.6, ps[-1] * 1.6)
    ax.set_xlabel("parâmetros do aluno (escala log)")
    ax.set_ylabel("C − B, SVM linear (pontos %)")
    ax.set_title("Lacuna destilação − treino direto vs tamanho do aluno", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ablacao(gaps, path) -> None:
    """Grade da ablação (Seção 5): lacuna C − B por tamanho x fração do pool, um painel por fração de rótulos."""
    g = gaps[gaps.probe == "linear_svm"]
    fracs, dfracs = sorted(g.fraction.unique()), sorted(g.data_frac.unique())
    fig, axes = plt.subplots(1, len(fracs), figsize=(3.6 * len(fracs), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    colors, w = dict(zip(dfracs, ["#9fc3ee", "#2a78d6"])), 0.38
    for ax, frac in zip(axes, fracs):
        s = g[g.fraction == frac]
        for i, size in enumerate(["small", "large"]):
            for j, df_ in enumerate(dfracs):
                r = s[(s["size"] == size) & (s.data_frac == df_)]
                if r.empty:
                    continue
                ax.bar(i + (j - (len(dfracs) - 1) / 2) * w, 100 * r.gap_C_minus_B.iloc[0], w * 0.92,
                       yerr=100 * r.spread.iloc[0], capsize=3, ecolor=INK2, color=colors[df_],
                       label=f"{int(df_ * 100)}% do pool" if (i == 0 and frac == fracs[0]) else None)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks([0, 1], ["small", "large"])
        ax.set_title(f"{int(round(frac * 100))}% rótulos", loc="left")
    axes[0].set_ylabel("C − B, SVM linear (pontos %)")
    fig.legend(loc="lower center", ncol=2, fontsize=8)
    fig.suptitle("Ablação: quantidade de dados não rotulados x tamanho do aluno", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figs_tsne() -> list[Path]:
    """Painel de quatro (A, B, C, D) por tamanho, colorido pela classe verdadeira (Seções 3.7 e 3.8)."""
    p = C.RESULTS / "tsne.npz"
    if not p.exists():
        return []
    z = np.load(p)
    labels = z["labels"]
    cls_path = C.CACHE / "classes.txt"
    names = cls_path.read_text(encoding="utf-8").splitlines() if cls_path.exists() else EUROSAT_CLASSES
    out = []
    for size, seeds in C.SEEDS.items():
        keys = [f"A_{size}_seed{seeds[0]}", f"B_{size}_seed{seeds[0]}", f"C_{size}_seed{seeds[0]}", "D_teacher"]
        if not all(k in z for k in keys):
            continue
        fig, axes = plt.subplots(1, 4, figsize=(17, 4.6))
        for ax, key, row in zip(axes, keys, "ABCD"):
            emb = z[key]
            for c in range(int(labels.max()) + 1):
                m = labels == c
                ax.scatter(emb[m, 0], emb[m, 1], s=5, color=CLASS_COLORS[c % 10], marker=CLASS_MARKERS[c % 10],
                           label=names[c] if c < len(names) else str(c), linewidths=0)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(ROW_LABEL[row] + ("" if row == "D" else f" ({size})"), loc="left", fontsize=10)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, loc="lower center", ncol=min(10, len(lab)), fontsize=8, markerscale=3)
        fig.suptitle(f"t-SNE das features de teste (mesmos parâmetros p/ todos) — aluno {size}, semente {seeds[0]}",
                     x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        path = C.RESULTS / f"fig_tsne_{size}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        out.append(path)
    return out


def fig_curvas_treino(path) -> None:
    """Perda e std das features por época, B e C, estudo principal (Seção 3.4: perda por época)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for j, row in enumerate(("B", "C")):
        for d in sorted(glob.glob(str(C.RESULTS / "runs" / f"{row}_*"))):
            name = Path(d).name
            if "_data" in name or not (Path(d) / "history.csv").exists():
                continue
            h = pd.read_csv(Path(d) / "history.csv")
            ls = SIZE_STYLE.get(name.split("_")[1], ("-", "o"))[0]
            axes[0, j].plot(h.epoch, h.loss, ls=ls, color=ROW_COLOR[row], alpha=0.85, lw=1.5)
            axes[1, j].plot(h.epoch, h.feat_std, ls=ls, color=ROW_COLOR[row], alpha=0.85, lw=1.5)
        axes[0, j].set_title(f"{ROW_LABEL[row]} — perda por época (— small, -- large)", loc="left", fontsize=10)
        axes[1, j].set_title("std por dimensão das features L2-normalizadas (colapso -> 0)", loc="left", fontsize=10)
        axes[1, j].set_xlabel("época")
        axes[1, j].set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# Tabelas + summary.md
# =============================================================================
def main() -> None:
    iniciar_log()
    _estilo()
    rd = C.RESULTS
    df = pd.read_csv(rd / "probe_results.csv")
    diag = pd.read_csv(rd / "diagnostics.csv")
    bench, tcost = _ler(rd / "benchmark.json"), _ler(rd / "teacher_cost.json")
    sanity, tuning = _ler(rd / "teacher_sanity.json"), _ler(rd / "tuning.json")
    runs_df = pd.DataFrame([ler_json(Path(p)) for p in glob.glob(str(rd / "runs" / "*" / "summary.json"))])
    enc_cost = bench.get("encoders", {})

    def custo_de(row, size) -> dict:
        e = enc_cost.get("teacher" if row == "D" else f"student_{size}", {})
        return {"params": e.get("params"), "feat_dim": e.get("feat_dim"), "gflops": e.get("gflops"),
                "latency_gpu_ms_per_img": e.get("latency_gpu", {}).get("ms_per_image"),
                "latency_cpu_ms_b1": e.get("latency_cpu", {}).get("ms_per_batch")}

    # ---- Seção 3.8: tabela de resultados com parâmetros, FLOPs e latência
    agg = agregar(df)
    extra = pd.DataFrame([{"row": r, "size": s, **custo_de(r, s)}
                          for r, s in agg[["row", "size"]].drop_duplicates().itertuples(index=False)])
    agg.merge(extra, on=["row", "size"], how="left").to_csv(rd / "results_table.csv", index=False)

    # ---- Seções 5 e 6: lacunas, ablação e diagnósticos
    gaps = tabela_lacunas(agg)
    gaps.to_csv(rd / "gap_table.csv", index=False)
    gaps[gaps.probe == "linear_svm"].pivot_table(index=["fraction", "size"], columns="data_frac",
                                                 values="gap_C_minus_B").to_csv(rd / "ablation_grid.csv")
    diag_agg = diag.groupby(["row", "size", "data_frac"]).agg(
        nmi=("nmi", "mean"), nmi_std=("nmi", "std"), ari=("ari", "mean"), ari_std=("ari", "std"),
        emb_std_ratio=("emb_std_ratio", "mean"), n=("nmi", "size")).reset_index().fillna(0.0)
    diag_agg.to_csv(rd / "diagnostics_table.csv", index=False)

    # ---- Seção 6.3: custo em GPU-h, incluindo o pré-treino publicado do professor
    cost_rows, t_cache_h = [], tcost.get("teacher_cache_gpu_hours", np.nan)
    main_runs = runs_df[(runs_df.data_frac == 1.0) & (runs_df.tag.fillna("") == "")] if not runs_df.empty else runs_df
    for size in C.STUDENT_SIZES:
        for frac in C.LABEL_FRACTIONS:
            g = gaps[(gaps["size"] == size) & (gaps.data_frac == 1.0) & (gaps.fraction == frac)
                     & (gaps.probe == "linear_svm")]
            if g.empty:
                continue
            hb = main_runs[(main_runs.row == "B") & (main_runs["size"] == size)].train_gpu_hours.mean()
            hc = main_runs[(main_runs.row == "C") & (main_runs["size"] == size)].train_gpu_hours.mean()
            gap = float(g.gap_C_minus_B.iloc[0])
            extra_local = hc + t_cache_h - hb          # negativo = C foi MAIS BARATO que B nesta máquina
            extra_total = extra_local + C.TEACHER_PRETRAIN_GPU_HOURS
            cost_rows.append({"size": size, "label_fraction": frac, "gap_C_minus_B_pts": 100 * gap,
                              "gpu_h_B": hb, "gpu_h_C_student": hc, "gpu_h_teacher_cache_one_off": t_cache_h,
                              "gpu_h_teacher_pretrain_published": C.TEACHER_PRETRAIN_GPU_HOURS,
                              "extra_gpu_h_C_local": extra_local, "extra_gpu_h_C_with_pretrain": extra_total,
                              "pts_per_extra_gpu_h_with_pretrain": 100 * gap / extra_total})
    cost_df = pd.DataFrame(cost_rows)
    cost_df.to_csv(rd / "cost_table.csv", index=False)

    # ---- figuras
    fig_eficiencia_rotulos(agg, rd / "fig_label_efficiency.png")
    fig_todas_sondas(agg, rd / "fig_label_efficiency_all_probes.png")
    params = {s: custo_de("B", s)["params"] for s in C.STUDENT_SIZES}
    if all(params.values()):
        fig_lacuna_vs_params(gaps, params, rd / "fig_gap_vs_params.png")
    if gaps.data_frac.nunique() > 1:
        fig_ablacao(gaps, rd / "fig_ablation.png")
    tsne_paths = figs_tsne()
    fig_curvas_treino(rd / "fig_training_curves.png")

    escrever_summary(agg, gaps, diag_agg, cost_df, runs_df, df, bench, tcost, sanity, tuning, enc_cost, tsne_paths)
    log.info("Tabelas, figuras e summary.md gerados em %s", rd)


def escrever_summary(agg, gaps, diag_agg, cost_df, runs_df, df, bench, tcost, sanity, tuning, enc_cost, tsne_paths):
    lr = tuning.get("chosen", {"B": C.LR_DEFAULT, "C": C.LR_DEFAULT})
    L = ["# Resultados — EuroSAT" + (" (MODO RÁPIDO: não usar no relatório)" if C.RAPIDO else ""), "",
         "Gerado automaticamente por `python -m src.resultados`. Valores em % de acurácia no teste, média ± desvio "
         "sobre todas as execuções (semente x sorteio do subconjunto rotulado).", "",
         "## Configuração", "",
         f"- EuroSAT, entrada do aluno {C.IMG_SIZE}px, professor `{C.TEACHER_NAME}` @ {C.TEACHER_RES}px; "
         f"K={C.N_VIEWS} views/imagem; {C.EPOCHS} épocas, batch {C.BATCH_SIZE}, AdamW (lr B={lr['B']:g}, "
         f"lr C={lr['C']:g}, wd={C.WEIGHT_DECAY}), warm-up {C.WARMUP_EPOCHS} épocas + cosseno, bf16.",
         f"- Sementes: {C.SEEDS}; sorteios de subconjunto rotulado por fração: {C.N_DRAWS}.",
         f"- Hardware: {bench.get('hardware', {})}", ""]
    if sanity:
        L += ["## Checagem de sanidade do professor", "",
              f"k-NN = {100 * sanity['knn_acc']:.1f}% (acaso {100 * sanity['chance']:.0f}%), std dos embeddings "
              f"= {sanity['emb_std']:.4f} (ref. 1/sqrt(d) = {sanity['emb_std_ref']:.4f}), NMI = {sanity['nmi']:.3f}, "
              f"ARI = {sanity['ari']:.3f} -> **{'aprovado' if sanity['passed'] else 'REPROVADO'}**.", ""]

    if enc_cost:  # Seções 2.1 e 3.8
        rows = [{"encoder": k, "params (M)": f"{e['params'] / 1e6:.2f}", "dim": e["feat_dim"],
                 "GFLOPs/img": f"{e['gflops']:.3f}", "entrada": f"{e['input_res']}px",
                 "GPU ms/img (b256 fp16)": f"{e['latency_gpu']['ms_per_image']:.4f}",
                 "CPU ms (b1 fp32)": f"{e['latency_cpu']['ms_per_batch']:.2f}"} for k, e in enc_cost.items()]
        L += ["## Encoders: parâmetros, FLOPs e latência", "", _md(pd.DataFrame(rows)), ""]

    m = agg[agg.data_frac == 1.0].copy()  # estudo principal
    m["enc"] = m.apply(lambda r: ROW_LABEL[r.row] + ("" if r.row == "D" else f" ({r['size']})"), axis=1)
    for probe in ("linear_svm", "knn", "rbf_svm"):
        s = m[m.probe == probe]
        piv = s.pivot_table(index="enc", columns="fraction", values="mean", aggfunc="first")
        sd = s.pivot_table(index="enc", columns="fraction", values="std_all", aggfunc="first")
        out = pd.DataFrame({"encoder": piv.index})
        for f in piv.columns:
            out[f"{int(round(f * 100))}% rótulos"] = [_pm(piv.loc[i, f], sd.loc[i, f]) for i in piv.index]
        L += [f"## Tabela de resultados — {PROBE_LABEL[probe]}", "", _md(out), ""]

    g = gaps[gaps.data_frac == 1.0].assign(gap=lambda x: (100 * x.gap_C_minus_B).round(2),
                                           spread_=lambda x: (100 * x.spread).round(2))
    L += ["## Lacuna C − B (estudo principal)", "",
          "`spread` = sqrt(std_B² + std_C²) sobre semente x sorteio; *conclusivo* só se |gap| > spread.", "",
          _md(g[["size", "fraction", "probe", "gap", "spread_", "verdict"]].rename(columns={"spread_": "spread"})), ""]

    lg = df[(df["size"] == "large") & (df.data_frac == 1.0) & (df.probe == "linear_svm") & df.row.isin(["A", "B", "C"])]
    if not lg.empty:  # Seção 2: com 2 sementes, mostrar as execuções individuais
        ind = lg.groupby(["row", "seed", "fraction"]).acc.mean().unstack("fraction").mul(100).round(2).reset_index()
        ind.columns = [str(c) for c in ind.columns]
        L += ["## Execuções individuais — aluno large (SVM linear, média dos sorteios)", "",
              "Com só 2 sementes o desvio-padrão é uma estimativa pobre (Seção 2); por isso as execuções aparecem "
              "individualmente.", "", _md(ind), ""]

    ab = gaps[gaps.probe == "linear_svm"]
    if ab.data_frac.nunique() > 1:  # Seção 5
        ab = ab.assign(cell=lambda x: [f"{100 * a:+.2f} ± {100 * b:.2f}" for a, b in zip(x.gap_C_minus_B, x.spread)])
        piv = ab.pivot_table(index=["fraction", "size"], columns="data_frac", values="cell", aggfunc="first")
        piv.columns = [f"pool {int(c * 100)}%" for c in piv.columns]
        L += ["## Ablação — lacuna C − B (SVM linear) por quantidade de dados não rotulados x tamanho", "",
              _md(piv.reset_index()), ""]

    d = diag_agg.copy()  # Seção 3.7
    d["NMI"] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(d.nmi, d.nmi_std)]
    d["ARI"] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(d.ari, d.ari_std)]
    d["std/ref"] = d.emb_std_ratio.round(2)
    L += ["## Diagnósticos não supervisionados (k-means no teste, k = nº de classes)", "",
          _md(d[["row", "size", "data_frac", "NMI", "ARI", "std/ref", "n"]]), ""]

    if not cost_df.empty:  # Seção 6.3
        L += ["## Custo em GPU-horas e ganho por GPU-hora", "",
              f"Cache do professor (one-off, compartilhado por todas as execuções de C): "
              f"{tcost.get('teacher_cache_gpu_hours', float('nan')):.4f} GPU-h nesta máquina. Pré-treino publicado do "
              f"professor (Caron et al., 2021, Tab. 8, extrapolado para 800 épocas em 16 GPUs): {C.TEACHER_PRETRAIN_GPU_HOURS:.0f} GPU-h.", "", _md(cost_df.round(4)), ""]
    if not runs_df.empty:
        tot = runs_df.train_gpu_hours.sum() + tcost.get("teacher_cache_gpu_hours", 0)
        L += [f"GPU-horas totais de treino deste estudo (todas as execuções + cache do professor): {tot:.2f} h.", ""]
        cc = runs_df[["name", "collapse_check"]].dropna()
        bad = [r["name"] for _, r in cc.iterrows() if not r["collapse_check"].get("passed", True)]
        L += [f"Checagem de colapso ao fim de cada treino: {len(cc) - len(bad)}/{len(cc)} aprovados"
              + (f"; reprovados: {bad}" if bad else "") + ".", ""]

    L += ["## Figuras", "", "- `fig_label_efficiency.png` — curva de eficiência de rótulos (figura principal)",
          "- `fig_label_efficiency_all_probes.png` — as três sondas", "- `fig_gap_vs_params.png` — C − B vs parâmetros",
          "- `fig_ablation.png` — grade da ablação", "- `fig_training_curves.png` — perdas e std por época"]
    L += [f"- `{p.name}` — painel t-SNE" for p in tsne_paths]
    (C.RESULTS / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
