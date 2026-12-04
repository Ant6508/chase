# Lance, suit ou arrête par tronçons (la nuit) une campagne de scripts/run_llm.py sur le
# LM Studio local (RX 6750 XT), détachée de Claude Code : son nettoyage des tâches de fond
# tue les longs runs quand la mémoire manque. L'équivalent de scripts/pod/campaign.sh.
#
#   .\scripts\local\campagne.ps1 start  <nom> <arguments de run_llm.py>
#   .\scripts\local\campagne.ps1 status <nom>
#   .\scripts\local\campagne.ps1 stop   <nom> [-KeepModel]
#
# Tout va dans results\<nom>\ (journal.jsonl, table.md, run.log, troncons.log). Relancer
# `start` avec le même nom et les mêmes arguments reprend aux seeds manquantes : un
# épisode coupé par `stop` est rejoué depuis le début. `stop` tue le run (le lanceur du
# venv ET l'interpréteur qu'il lance), puis décharge le modèle pour libérer le GPU.
param(
    [Parameter(Mandatory)][ValidateSet('start', 'status', 'stop')][string]$Cmd,
    [Parameter(Mandatory)][string]$Name,
    [switch]$KeepModel,
    [Parameter(ValueFromRemainingArguments)][string[]]$RunArgs
)
$ErrorActionPreference = 'Stop'

$Repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$Dir = Join-Path $Repo "results\$Name"
$Journal = Join-Path $Dir 'journal.jsonl'
$Log = Join-Path $Dir 'run.log'
$Troncons = Join-Path $Dir 'troncons.log'
$Lms = "$env:USERPROFILE\.lmstudio\bin\lms.exe"
$Identifier = 'gemma-4-12b-a1'   # = LLMConfig.model
# 2 créneaux de 8192 tokens, comme les créneaux du pod (un appel A2 : ~2500 tokens de
# prompt et jusqu'à 5600 de complétion). À 4 créneaux, la carte de 12 Go déborde.
$Context = 16384
$Parallel = 2

function Invoke-Lms {
    # lms écrit sur stderr même quand tout va bien : sous PowerShell 5.1 et
    # ErrorActionPreference=Stop, ce serait une erreur fatale
    $ErrorActionPreference = 'Continue'
    & $Lms @args 2>&1 | Out-String
}

function Get-RunProcesses {
    # le lanceur .venv\Scripts\python.exe et l'interpréteur qu'il lance ont la même
    # ligne de commande : on les prend tous les deux
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
        Where-Object { $_.CommandLine -and $_.CommandLine.Contains($Journal) }
}

function Get-Episodes {
    if (Test-Path $Journal) { @(Select-String -Path $Journal -Pattern '"seed"').Count } else { 0 }
}

function Write-Troncon([string]$Event) {
    "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Event ; épisodes terminés : $(Get-Episodes)" |
        Add-Content -Path $Troncons -Encoding utf8
}

function Get-Vram {
    $s = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples |
        Sort-Object CookedValue -Descending | Select-Object -First 1
    '{0:N2} Gio de VRAM' -f ($s.CookedValue / 1GB)
}

function Confirm-Model {
    # recharge si le modèle n'est pas chargé avec ces réglages ; décodage spéculatif
    # coupé explicitement : il n'existait pas dans le LM Studio des campagnes A2
    $loaded = Invoke-Lms ps --json | ConvertFrom-Json |
        Where-Object { $_.identifier -eq $Identifier -and $_.contextLength -eq $Context -and
                       $_.parallel -eq $Parallel -and $_.selectedVariant -eq 'google/gemma-4-12b@q6_k' }
    if (-not $loaded) {
        Invoke-Lms unload --all | Out-Null
        Invoke-Lms load 'google/gemma-4-12b' --gpu max --context-length $Context --parallel $Parallel `
            --no-speculative-draft-mtp --identifier $Identifier -y | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "le chargement du modèle a échoué" }
    }
    Invoke-Lms server start --port 1234 | Out-Null
    $models = Invoke-RestMethod http://127.0.0.1:1234/v1/models
    if (-not ($models.data | Where-Object id -eq $Identifier)) {
        throw "le serveur LM Studio ne sert pas $Identifier"
    }
}

switch ($Cmd) {
    'start' {
        if (Get-RunProcesses) { throw "$Name tourne déjà" }
        if (-not $RunArgs) { throw "arguments de run_llm.py manquants" }
        New-Item -ItemType Directory -Force $Dir | Out-Null
        Confirm-Model
        $py = Join-Path $Repo '.venv\Scripts\python.exe'
        $quoted = ($RunArgs | ForEach-Object { if ($_ -match '\s') { "`"$_`"" } else { $_ } }) -join ' '
        $line = "set PYTHONUTF8=1&& cd /d `"$Repo`" && `"$py`" -u -m scripts.run_llm $quoted " +
                "--base-url http://127.0.0.1:1234/v1 --journal `"$Journal`" " +
                "--out `"$(Join-Path $Dir 'table.md')`" >> `"$Log`" 2>&1"
        Start-Process cmd.exe -ArgumentList '/c', "`"$line`"" -WindowStyle Hidden
        Start-Sleep -Seconds 5
        if (-not (Get-RunProcesses)) { Get-Content $Log -Tail 20; throw "$Name n'a pas démarré" }
        Write-Troncon 'start'
        "$Name lancé ; suivi : .\scripts\local\campagne.ps1 status $Name"
    }
    'status' {
        if (Get-RunProcesses) { "${Name} : en cours" } else { "${Name} : arrêté" }
        "épisodes terminés : $(Get-Episodes)"
        if (Test-Path $Log) { Get-Content $Log -Tail 5 }
        Get-Vram
    }
    'stop' {
        $procs = @(Get-RunProcesses)
        if ($procs) {
            $procs | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
            Start-Sleep -Seconds 2
            if (Get-RunProcesses) { throw "des processus de $Name tournent encore" }
            Write-Troncon 'stop'
            "$Name arrêté ($($procs.Count) processus)"
        } else { "$Name ne tournait pas" }
        if (-not $KeepModel) { Invoke-Lms unload --all | Out-Null; "modèle déchargé" }
    }
}
