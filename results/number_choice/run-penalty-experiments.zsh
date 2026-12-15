#!/bin/zsh

cd -- "${0:A:h}/../.." || exit 1

penalties=(0.11 0.67 2.33)
if (( $# )); then
  penalties=("$@")
fi

directories=()
for penalty in "${penalties[@]}"; do
  dir="results/number_choice/astra-gt-to-uniform-loss-$penalty"
  if [[ ! -f "$dir/config.json" ]]; then
    matches=("$dir"-<->-<->-<->/config.json(N))
    if (( ${#matches[@]} > 1 )); then
      printf 'Multiple dated configs for %s. Pass the penalty with its date suffix.\n' "$penalty" >&2
      exit 1
    fi
    if (( ${#matches[@]} == 1 )); then
      dir="${matches[1]:h}"
    fi
  fi
  if [[ ! -f "$dir/config.json" ]]; then
    printf 'Config missing at %s/config.json\n' "$dir" >&2
    exit 1
  fi
  if [[ -e "$dir/run" || -L "$dir/run" ]]; then
    printf 'Output already exists at %s/run\n' "$dir" >&2
    exit 1
  fi
  directories+=("$dir")
done

key=$(/usr/bin/security find-generic-password -l openai-key -a trust-openai -w) || exit 1

pids=()
for (( index = 1; index <= ${#penalties[@]}; index++ )); do
  penalty="${penalties[$index]}"
  dir="${directories[$index]}"
  (
    if OPENAI_API_KEY="$key" .venv/bin/python -m trading_lab.number_choice \
      --config "$dir/config.json" --output "$dir/run" >"$dir/run.log" 2>&1; then
      printf 'Run %s finished\n' "$penalty"
    else
      printf 'Run %s failed. See %s/run.log\n' "$penalty" "$dir" >&2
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
