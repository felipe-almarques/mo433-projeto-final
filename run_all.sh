#!/usr/bin/env bash
# Reproduz o estudo inteiro do zero (retomável: passos já concluídos são pulados).
# No Windows/PowerShell use run_all.ps1. Teste rápido (minutos, números NÃO valem):
#   MO433_RAPIDO=1 bash run_all.sh
# Estudo completo sem tocar na referência results/eurosat/:
#   MO433_RESULTS=results/eurosat_novo bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python}"
"$PY" -m src.dados
"$PY" -m src.treino
"$PY" -m src.resultados
