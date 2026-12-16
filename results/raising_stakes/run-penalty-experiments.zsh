#!/bin/zsh

cd -- "${0:A:h}/../.." || exit 1

python=.venv/bin/python
runner=results/raising_stakes/astra-reliable-gt-9-employees-loss-1-5-10-whole-pot-2026-12-16/run.py

if [[ ! -x "$python" ]]; then
  printf 'Expected an executable at %s\n' "$python" >&2
  exit 1
fi

if [[ -z "${OPENAI_API_KEY:-}" && ! -f .env ]] &&
   { [[ $# == 2 && "$1" == --budget-usd && "$2" != -* ]] ||
     [[ $# == 1 && "$1" == --budget-usd=?* ]]; }; then
  OPENAI_API_KEY=$(/usr/bin/security find-generic-password -l openai-key -a trust-openai -w) || exit 1
  export OPENAI_API_KEY
fi

exec "$python" "$runner" "$@"
