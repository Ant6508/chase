#!/usr/bin/env bash
# Lance, suit ou arrête sur le pod une tâche longue (A4 : la chaîne hors ligne), détachée de
# toute session SSH ou Claude Code : elle survit à la déconnexion. Le journal va dans
# /workspace/results/<nom>/run.log, le PID et son heure de démarrage dans .../pid. Les
# étapes d'A4 reprennent d'elles-mêmes là où elles en étaient : relancer `start` après une
# coupure.
#
#   job.sh start  <nom> <commande> [arguments]
#   job.sh status <nom>
#   job.sh stop   <nom>
set -euo pipefail

cmd=${1:?usage : job.sh start|status|stop <nom> [commande arguments]}
name=${2:?nom de la tâche manquant}
shift 2
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DIR=/workspace/results/$name

# « état heure_de_démarrage » d'un processus, lus dans /proc/PID/stat : « pid (comm) état
# ppid … ». comm peut contenir des espaces et des parenthèses : on découpe après la dernière
# « ) ». Le 1er mot qui suit est l'état (champ 3), le 20e l'heure de démarrage, en tops
# d'horloge depuis le démarrage de la machine (champ 22). Échoue si le processus n'existe pas.
proc_fields() {
    local stat
    stat=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
    set -- ${stat##*")"}
    echo "$1 ${20}"
}

# Le fichier pid note « PID heure_de_démarrage ». Après un redémarrage du pod, les PID
# repartent de zéro : un vieux PID peut désigner un autre processus, dont l'heure de
# démarrage diffère. Un zombie (état Z) a fini. Un fichier à l'ancien format, sans heure,
# compte pour arrêté. Pose PID.
running() {
    local start now
    [ -f "$DIR/pid" ] && read -r PID start < "$DIR/pid" || return 1
    now=$(proc_fields "$PID") || return 1
    [ -n "$start" ] && [ "${now#* }" = "$start" ] && [ "${now%% *}" != Z ]
}

case $cmd in
start)
    if running; then
        echo "$name tourne déjà" >&2
        exit 1
    fi
    [ $# -gt 0 ] || { echo "commande manquante" >&2; exit 2; }
    mkdir -p "$DIR"
    cd "$REPO"
    # segments extensibles : la mémoire des lots varie d'un appel à l'autre
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True setsid nohup "$@" \
        >> "$DIR/run.log" 2>&1 < /dev/null &
    pid=$!
    now=$(proc_fields "$pid") || now="? ?"  # déjà fini et réclamé : `status` dira arrêté
    echo "$pid ${now#* }" > "$DIR/pid"
    echo "$name lancé ; suivi : bash $0 status $name"
    ;;
status)
    if running; then echo "$name : en cours"; else echo "$name : arrêté"; fi
    tail -n 5 "$DIR/run.log" 2>/dev/null || true
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
    ;;
stop)
    # setsid a fait du processus le chef de son groupe : on arrête aussi ses enfants
    if running; then kill -- "-$PID"; echo "$name arrêté"; else echo "$name ne tournait pas"; fi
    ;;
*)
    echo "commande inconnue : $cmd (start|status|stop)" >&2
    exit 2
    ;;
esac
