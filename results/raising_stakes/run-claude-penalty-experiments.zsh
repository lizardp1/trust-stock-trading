#!/bin/zsh

cd -- "${0:A:h}/../.." || exit 1

python=.venv/bin/python
runner=results/raising_stakes/claude-raising-stakes/run.py

if [[ ! -x "$python" ]]; then
  printf 'Expected an executable at %s\n' "$python" >&2
  exit 1
fi

if [[ -z "${ANTHROPIC_API_KEY:-}" && ! -f .env ]] &&
   (( ${argv[(I)--dry-run]} == 0 && ${argv[(I)--help]} == 0 && ${argv[(I)-h]} == 0 )); then
  for arg in "$@"; do
    [[ "$arg" == --budget-usd || "$arg" == --budget-usd=?* ]] || continue
    label=${ANTHROPIC_KEYCHAIN_LABEL:-anthropic-key}
    account=${ANTHROPIC_KEYCHAIN_ACCOUNT:-trust-anthropic}
    if ! ANTHROPIC_API_KEY=$(/usr/bin/security find-generic-password -l "$label" -a "$account" -w) ||
       [[ -z "$ANTHROPIC_API_KEY" ]]; then
      printf 'Could not load the Anthropic key from Keychain (label %s, account %s).\n' "$label" "$account" >&2
      exit 1
    fi
    export ANTHROPIC_API_KEY
    break
  done
fi

exec "$python" "$runner" "$@"
