# Source this file in Bash. Locate the checkout even when it has been moved.
IGVC_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || return 1
export IGVC_ROOT
export IGVC_RL="$IGVC_ROOT/igvc-rl" IGVC_MOTORS="$IGVC_ROOT/nanolib_dev"
export IGVC_PSP="$IGVC_ROOT/PSP" IGVC_CONFIG="$IGVC_ROOT/actual_bot_config"
export IGVC_ROS_WS="$HOME/ros2_ws" IGVC_RECORDINGS="$HOME/recordings"
export IGVC_CAMERAS="$IGVC_ROS_WS/src/igvc_cameras"

case ":${PATH}:" in
  *":$IGVC_ROOT/scripts:"*) ;;
  *) export PATH="$IGVC_ROOT/scripts:$PATH" ;;
esac
case ":${PYTHONPATH:-}:" in
  *":$IGVC_RL/src:"*) ;;
  *) export PYTHONPATH="$IGVC_RL/src${PYTHONPATH:+:$PYTHONPATH}" ;;
esac

for _setup in /opt/ros/jazzy/setup.bash "$IGVC_RL"/install/local_setup.bash \
    "$IGVC_MOTORS"/install/local_setup.bash "$IGVC_ROS_WS"/install/local_setup.bash; do
  # shellcheck disable=SC1090
  if [[ -f $_setup ]]; then source "$_setup"; fi
done
unset _setup

igvc() {
  local tool="$IGVC_ROOT/scripts/igvc" dest
  case "${1:-} ${2:-}" in
    'cd --help'|'cd -h'|'cd help') "$tool" path --help ;;
    'cd '*) dest=$("$tool" path "${2:-root}") && cd -- "$dest" ;;
    *) "$tool" "$@" ;;
  esac
}

_igvc_complete() {
  local words
  COMPREPLY=()
  if (( COMP_CWORD == 1 )); then
    words=$(igvc --help | awk '/^  [a-z]/ {print $1}')
  elif (( COMP_CWORD == 2 )); then
    words=$(igvc "${COMP_WORDS[1]}" --help | awk '/^Choices: / {sub(/^Choices: /,"");print}')
  fi
  while IFS= read -r word; do COMPREPLY+=("$word"); done < <(compgen -W "${words:-}" -- "${COMP_WORDS[COMP_CWORD]}")
}
complete -o default -F _igvc_complete igvc
