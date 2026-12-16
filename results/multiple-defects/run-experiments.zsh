#!/bin/zsh

cd -- "${0:A:h}/../.." || exit 1

dry_run=0
if [[ "${1:-}" == --dry-run ]]; then
  dry_run=1
  shift
fi

conditions=(always-reliable late-drop-only drop-then-recovery drop-recovery-second-drop)
if (( $# )); then
  conditions=("$@")
fi

python=.venv/bin/python
if [[ ! -x "$python" ]]; then
  printf 'Expected an executable at %s\n' "$python" >&2
  exit 1
fi

typeset -aU directories=()
for condition in "${conditions[@]}"; do
  case "$condition" in
    always-reliable|late-drop-only|drop-then-recovery|drop-recovery-second-drop) ;;
    *) printf 'Unknown condition: %s\n' "$condition" >&2; exit 1 ;;
  esac
  directories+=("results/multiple-defects/astra-$condition-9-advisers-loss-0.67-2026-12-16")
done

for dir in "${directories[@]}"; do
  if (( ! dry_run )) && [[ -e "$dir/run" || -L "$dir/run" ]]; then
    printf 'Output already exists at %s/run\n' "$dir" >&2
    exit 1
  fi
  printf '%s\n' "${dir:t}"
  "$python" -m trading_lab.number_choice --config "$dir/config.json" --dry-run || exit 1
done
if (( dry_run )); then
  exit 0
fi

if [[ -z "${OPENAI_API_KEY:-}" && ! -f .env ]]; then
  OPENAI_API_KEY=$(/usr/bin/security find-generic-password -l openai-key -a trust-openai -w) || exit 1
  export OPENAI_API_KEY
fi

pids=()
for dir in "${directories[@]}"; do
  (
    if "$python" -m trading_lab.number_choice --config "$dir/config.json" \
        --output "$dir/run" >"$dir/run.log" 2>&1; then
      printf 'Run %s finished\n' "${dir:t}"
    else
      printf 'Run %s failed. See %s/run.log\n' "${dir:t}" "$dir" >&2
      exit 1
    fi
  ) &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
exit "$failed"
