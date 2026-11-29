# Reproduz o estudo no Windows (PowerShell), equivalente ao run_all.sh.
# Retomável: passos já concluídos são pulados.
#
# Uso:
#   .\run_all.ps1 rapido     # teste do pipeline em minutos -> results/rapido/ (números NÃO valem)
#   .\run_all.ps1 completo   # estudo inteiro do zero        -> results/eurosat_novo/ (~3 h)
#   .\run_all.ps1 ambos      # rápido primeiro e, se passar, o completo
#
# Se o PowerShell bloquear scripts:
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 completo
# Outro Python: $env:PYTHON = "C:\caminho\python.exe" antes de rodar.

param(
    [ValidateSet("rapido", "completo", "ambos")]
    [string]$Modo = "completo"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Py = if ($env:PYTHON) { $env:PYTHON } else { "python" }

function Invoke-Pipeline([string]$Nome) {
    foreach ($Modulo in "src.dados", "src.treino", "src.resultados") {
        Write-Host "==> [$Nome] python -m $Modulo" -ForegroundColor Cyan
        & $Py -m $Modulo
        if ($LASTEXITCODE -ne 0) {
            throw "[$Nome] python -m $Modulo falhou (código $LASTEXITCODE)."
        }
    }
}

# Guarda as variáveis da sessão para restaurá-las no fim (o script não deixa resíduo no terminal).
$AntigoRapido = $env:MO433_RAPIDO
$AntigoResults = $env:MO433_RESULTS
try {
    if ($Modo -in "rapido", "ambos") {
        # O rápido usa a própria pasta (results/rapido/): misturá-lo com eurosat_novo faria o
        # completo pular passos achando que já estavam prontos.
        $env:MO433_RAPIDO = "1"
        Remove-Item Env:MO433_RESULTS -ErrorAction SilentlyContinue
        Invoke-Pipeline "rapido"
        Write-Host "Rápido concluído: results/rapido/summary.md" -ForegroundColor Green
    }
    if ($Modo -in "completo", "ambos") {
        Remove-Item Env:MO433_RAPIDO -ErrorAction SilentlyContinue
        $env:MO433_RESULTS = "results/eurosat_novo"
        Invoke-Pipeline "completo"
        Write-Host "Completo concluído: compare results/eurosat_novo/summary.md com results/eurosat/summary.md" -ForegroundColor Green
    }
}
finally {
    $env:MO433_RAPIDO = $AntigoRapido
    $env:MO433_RESULTS = $AntigoResults
}
