# Resultados — EuroSAT

Gerado automaticamente por `python -m src.resultados`. Valores em % de acurácia no teste, média ± desvio sobre todas as execuções (semente x sorteio do subconjunto rotulado).

## Configuração

- EuroSAT, entrada do aluno 64px, professor `vit_small_patch16_224.dino` @ 224px; K=8 views/imagem; 100 épocas, batch 256, AdamW (lr B=0.002, lr C=0.002, wd=0.05), warm-up 3 épocas + cosseno, bf16.
- Sementes: {'small': [0, 1, 2], 'large': [0, 1]}; sorteios de subconjunto rotulado por fração: 3.
- Hardware: {'python': '3.13.7', 'torch': '2.11.0+cu128', 'cuda_available': True, 'cpu_count': 12, 'platform': 'win32', 'gpu': 'NVIDIA GeForce RTX 4060', 'gpu_memory_gb': 8.0, 'cuda': '12.8', 'cudnn': 91900}

## Checagem de sanidade do professor

k-NN = 95.5% (acaso 10%), std dos embeddings = 0.0382 (ref. 1/sqrt(d) = 0.0510), NMI = 0.760, ARI = 0.712 -> **aprovado**.

## Encoders: parâmetros, FLOPs e latência

| encoder | params (M) | dim | GFLOPs/img | entrada | GPU ms/img (b256 fp16) | CPU ms (b1 fp32) |
|---|---|---|---|---|---|---|
| student_small | 0.70 | 128 | 0.070 | 64px | 0.0178 | 1.81 |
| student_large | 6.28 | 384 | 0.626 | 64px | 0.0557 | 6.37 |
| teacher | 21.67 | 384 | 9.197 | 224px | 0.5770 | 40.43 |

## Tabela de resultados — SVM linear

| encoder | 1% rótulos | 10% rótulos | 50% rótulos | 100% rótulos |
|---|---|---|---|---|
| A: aleatório (large) | 34.0 ± 2.0 | 48.5 ± 1.1 | 59.1 ± 0.7 | 61.1 ± 0.7 |
| A: aleatório (small) | 31.5 ± 1.3 | 44.4 ± 1.9 | 49.0 ± 2.0 | 49.8 ± 2.1 |
| B: VICReg direto (large) | 86.9 ± 0.8 | 89.7 ± 0.3 | 91.4 ± 0.1 | 92.4 ± 0.0 |
| B: VICReg direto (small) | 80.2 ± 0.8 | 86.4 ± 0.6 | 88.6 ± 0.1 | 88.9 ± 0.0 |
| C: destilado (large) | 90.4 ± 1.0 | 94.0 ± 0.4 | 95.5 ± 0.2 | 96.2 ± 0.3 |
| C: destilado (small) | 87.8 ± 0.8 | 92.7 ± 0.2 | 94.3 ± 0.4 | 94.6 ± 0.3 |
| D: professor ViT-S/16 | 89.1 ± 0.7 | 94.5 ± 0.1 | 96.5 ± 0.2 | 97.1 ± 0.0 |

## Tabela de resultados — k-NN

| encoder | 1% rótulos | 10% rótulos | 50% rótulos | 100% rótulos |
|---|---|---|---|---|
| A: aleatório (large) | 33.8 ± 1.7 | 43.7 ± 1.4 | 46.2 ± 0.7 | 47.2 ± 0.8 |
| A: aleatório (small) | 30.9 ± 1.2 | 38.7 ± 0.7 | 41.6 ± 0.3 | 43.0 ± 0.5 |
| B: VICReg direto (large) | 86.4 ± 0.3 | 90.2 ± 0.4 | 91.2 ± 0.3 | 91.5 ± 0.1 |
| B: VICReg direto (small) | 80.6 ± 0.5 | 85.8 ± 0.3 | 87.5 ± 0.3 | 88.1 ± 0.2 |
| C: destilado (large) | 87.1 ± 0.9 | 93.0 ± 0.4 | 94.9 ± 0.2 | 95.4 ± 0.2 |
| C: destilado (small) | 85.5 ± 0.5 | 91.4 ± 0.3 | 93.2 ± 0.2 | 93.7 ± 0.1 |
| D: professor ViT-S/16 | 85.0 ± 1.3 | 92.5 ± 0.3 | 95.0 ± 0.1 | 95.5 ± 0.0 |

## Tabela de resultados — SVM RBF

| encoder | 1% rótulos | 10% rótulos | 50% rótulos | 100% rótulos |
|---|---|---|---|---|
| A: aleatório (large) | 41.8 ± 1.2 | 58.5 ± 0.5 | 64.1 ± 0.3 | 64.0 ± 0.4 |
| A: aleatório (small) | 36.4 ± 2.0 | 49.8 ± 2.1 | 54.8 ± 1.7 | 54.7 ± 1.6 |
| B: VICReg direto (large) | 87.9 ± 0.8 | 91.4 ± 0.3 | 92.3 ± 0.1 | 92.3 ± 0.1 |
| B: VICReg direto (small) | 82.7 ± 1.0 | 87.7 ± 0.3 | 89.4 ± 0.1 | 89.4 ± 0.2 |
| C: destilado (large) | 91.5 ± 0.3 | 95.5 ± 0.1 | 96.8 ± 0.1 | 96.7 ± 0.1 |
| C: destilado (small) | 89.5 ± 0.4 | 93.7 ± 0.2 | 95.0 ± 0.2 | 95.0 ± 0.2 |
| D: professor ViT-S/16 | 91.4 ± 0.3 | 96.3 ± 0.3 | 97.7 ± 0.1 | 97.7 ± 0.1 |

## Lacuna C − B (estudo principal)

`spread` = sqrt(std_B² + std_C²) sobre semente x sorteio; *conclusivo* só se |gap| > spread.

| size | fraction | probe | gap | spread | verdict |
|---|---|---|---|---|---|
| large | 0.01 | knn | 0.72 | 0.92 | inconclusivo |
| large | 0.01 | linear_svm | 3.5 | 1.29 | C > B |
| large | 0.01 | rbf_svm | 3.61 | 0.82 | C > B |
| large | 0.1 | knn | 2.85 | 0.52 | C > B |
| large | 0.1 | linear_svm | 4.24 | 0.49 | C > B |
| large | 0.1 | rbf_svm | 4.1 | 0.34 | C > B |
| large | 0.5 | knn | 3.66 | 0.3 | C > B |
| large | 0.5 | linear_svm | 4.13 | 0.25 | C > B |
| large | 0.5 | rbf_svm | 4.48 | 0.19 | C > B |
| large | 1.0 | knn | 3.82 | 0.27 | C > B |
| large | 1.0 | linear_svm | 3.8 | 0.25 | C > B |
| large | 1.0 | rbf_svm | 4.47 | 0.19 | C > B |
| small | 0.01 | knn | 4.88 | 0.73 | C > B |
| small | 0.01 | linear_svm | 7.59 | 1.12 | C > B |
| small | 0.01 | rbf_svm | 6.78 | 1.08 | C > B |
| small | 0.1 | knn | 5.55 | 0.48 | C > B |
| small | 0.1 | linear_svm | 6.23 | 0.61 | C > B |
| small | 0.1 | rbf_svm | 5.99 | 0.35 | C > B |
| small | 0.5 | knn | 5.74 | 0.32 | C > B |
| small | 0.5 | linear_svm | 5.74 | 0.39 | C > B |
| small | 0.5 | rbf_svm | 5.63 | 0.25 | C > B |
| small | 1.0 | knn | 5.62 | 0.22 | C > B |
| small | 1.0 | linear_svm | 5.71 | 0.27 | C > B |
| small | 1.0 | rbf_svm | 5.61 | 0.26 | C > B |

## Execuções individuais — aluno large (SVM linear, média dos sorteios)

Com só 2 sementes o desvio-padrão é uma estimativa pobre (Seção 2); por isso as execuções aparecem individualmente.

| row | seed | 0.01 | 0.1 | 0.5 | 1.0 |
|---|---|---|---|---|---|
| A | 0 | 35.43 | 49.33 | 59.62 | 61.8 |
| A | 1 | 32.6 | 47.65 | 58.49 | 60.48 |
| B | 0 | 86.8 | 89.56 | 91.36 | 92.44 |
| B | 1 | 87.09 | 89.87 | 91.43 | 92.43 |
| C | 0 | 90.59 | 93.97 | 95.46 | 96.0 |
| C | 1 | 90.3 | 93.94 | 95.59 | 96.46 |

## Ablação — lacuna C − B (SVM linear) por quantidade de dados não rotulados x tamanho

| fraction | size | pool 50% | pool 100% |
|---|---|---|---|
| 0.01 | large | +6.51 ± 1.15 | +3.50 ± 1.29 |
| 0.01 | small | +12.25 ± 0.80 | +7.59 ± 1.12 |
| 0.1 | large | +7.07 ± 0.46 | +4.24 ± 0.49 |
| 0.1 | small | +10.40 ± 0.41 | +6.23 ± 0.61 |
| 0.5 | large | +6.17 ± 0.38 | +4.13 ± 0.25 |
| 0.5 | small | +9.52 ± 0.29 | +5.74 ± 0.39 |
| 1.0 | large | +5.87 ± 0.31 | +3.80 ± 0.25 |
| 1.0 | small | +9.59 ± 0.26 | +5.71 ± 0.27 |

## Diagnósticos não supervisionados (k-means no teste, k = nº de classes)

| row | size | data_frac | NMI | ARI | std/ref | n |
|---|---|---|---|---|---|---|
| A | large | 1.0 | 0.248 ± 0.010 | 0.155 ± 0.010 | 0.09 | 2 |
| A | small | 1.0 | 0.227 ± 0.023 | 0.142 ± 0.009 | 0.11 | 3 |
| B | large | 0.5 | 0.655 ± 0.026 | 0.572 ± 0.044 | 0.7 | 2 |
| B | large | 1.0 | 0.736 ± 0.017 | 0.698 ± 0.025 | 0.72 | 2 |
| B | small | 0.5 | 0.563 ± 0.007 | 0.447 ± 0.017 | 0.62 | 3 |
| B | small | 1.0 | 0.644 ± 0.023 | 0.549 ± 0.032 | 0.64 | 3 |
| C | large | 0.5 | 0.761 ± 0.007 | 0.686 ± 0.010 | 0.57 | 2 |
| C | large | 1.0 | 0.791 ± 0.008 | 0.719 ± 0.015 | 0.59 | 2 |
| C | small | 0.5 | 0.703 ± 0.011 | 0.631 ± 0.024 | 0.56 | 3 |
| C | small | 1.0 | 0.745 ± 0.014 | 0.677 ± 0.010 | 0.55 | 3 |
| D | teacher | 1.0 | 0.760 ± 0.000 | 0.712 ± 0.000 | 0.75 | 1 |

## Custo em GPU-horas e ganho por GPU-hora

Cache do professor (one-off, compartilhado por todas as execuções de C): 0.0871 GPU-h nesta máquina. Pré-treino publicado do professor (Caron et al., 2021, Tab. 8, extrapolado para 800 épocas em 16 GPUs): 3100 GPU-h.

| size | label_fraction | gap_C_minus_B_pts | gpu_h_B | gpu_h_C_student | gpu_h_teacher_cache_one_off | gpu_h_teacher_pretrain_published | extra_gpu_h_C_local | extra_gpu_h_C_with_pretrain | pts_per_extra_gpu_h_with_pretrain |
|---|---|---|---|---|---|---|---|---|---|
| small | 0.01 | 7.5905 | 0.153 | 0.0503 | 0.0871 | 3100.0 | -0.0156 | 3099.9844 | 0.0024 |
| small | 0.1 | 6.2263 | 0.153 | 0.0503 | 0.0871 | 3100.0 | -0.0156 | 3099.9844 | 0.002 |
| small | 0.5 | 5.7407 | 0.153 | 0.0503 | 0.0871 | 3100.0 | -0.0156 | 3099.9844 | 0.0019 |
| small | 1.0 | 5.7099 | 0.153 | 0.0503 | 0.0871 | 3100.0 | -0.0156 | 3099.9844 | 0.0018 |
| large | 0.01 | 3.4969 | 0.2718 | 0.1021 | 0.0871 | 3100.0 | -0.0826 | 3099.9174 | 0.0011 |
| large | 0.1 | 4.2438 | 0.2718 | 0.1021 | 0.0871 | 3100.0 | -0.0826 | 3099.9174 | 0.0014 |
| large | 0.5 | 4.1265 | 0.2718 | 0.1021 | 0.0871 | 3100.0 | -0.0826 | 3099.9174 | 0.0013 |
| large | 1.0 | 3.7963 | 0.2718 | 0.1021 | 0.0871 | 3100.0 | -0.0826 | 3099.9174 | 0.0012 |

GPU-horas totais de treino deste estudo (todas as execuções + cache do professor): 2.11 h.

Checagem de colapso ao fim de cada treino: 20/20 aprovados.

## Figuras

- `fig_label_efficiency.png` — curva de eficiência de rótulos (figura principal)
- `fig_label_efficiency_all_probes.png` — as três sondas
- `fig_gap_vs_params.png` — C − B vs parâmetros
- `fig_ablation.png` — grade da ablação
- `fig_training_curves.png` — perdas e std por época
- `fig_tsne_small.png` — painel t-SNE
- `fig_tsne_large.png` — painel t-SNE
