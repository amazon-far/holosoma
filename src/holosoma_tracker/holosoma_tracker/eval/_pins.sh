# Helpers shared by the kit's setup scripts (sourced, not run): tool checks, pinned checkouts, JSON pins and sha256
# checks.

require_tools() {  # require_tools <tool>...
  local tool
  for tool in "$@"; do
    command -v "${tool}" >/dev/null 2>&1 || { echo "[FAIL] ${tool} is required" >&2; exit 1; }
  done
}

json_pin() {  # json_pin <json file> <name> <python expression over the parsed file, bound to <name>>
  python3 -c "import json, sys; $2 = json.load(open(sys.argv[1])); print($3)" "$1"
}

checkout_pinned() {  # checkout_pinned <dir> <repository> <commit>: a clone of <repository> in <dir>, at <commit>
  [ -e "$1/.git" ] || git clone "$2" "$1"
  if [ "$(git -C "$1" rev-parse HEAD)" != "$3" ]; then
    git -C "$1" fetch origin
    git -C "$1" checkout --detach "$3"
  fi
}

check_sha256() {  # check_sha256 <file> <expected> <label>
  local got
  got="$(python3 -c "import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], 'rb').read()).hexdigest())" "$1")"
  if [ "${got}" != "$2" ]; then
    echo "[FAIL] $3: sha256 ${got} != $2 ($1)" >&2
    exit 1
  fi
  echo "    sha256 ok  $3"
}
