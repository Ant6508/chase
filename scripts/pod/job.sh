#!/usr/bin/env bash
# Lance, suit ou arrête sur le pod une tâche longue (A4 : la chaîne hors ligne), détachée de
# toute session SSH ou Claude Code : elle survit à la déconnexion. Le journal va dans
# /workspace/results/<nom>/run.log, le PID dans .../pid. Les étapes d'A4 reprennent
# d'elles-mêmes là où elles en étaient : relancer `start` après une coupure.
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

running() { [ -f "$DIR/pid" ] && kill -0 "$(cat "$DIR/pid")" 2>/dev/null; }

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
    echo $! > "$DIR/pid"
    echo "$name lancé ; suivi : bash $0 status $name"
    ;;
status)
    if running; then echo "$name : en cours"; else echo "$name : arrêté"; fi
    tail -n 5 "$DIR/run.log" 2>/dev/null || true
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader
    ;;
stop)
    # setsid a fait du processus le chef de son groupe : on arrête aussi ses enfants
    if running; then kill -- "-$(cat "$DIR/pid")"; echo "$name arrêté"; else echo "$name ne tournait pas"; fi
    ;;
*)
    echo "commande inconnue : $cmd (start|status|stop)" >&2
    exit 2
    ;;
esac
