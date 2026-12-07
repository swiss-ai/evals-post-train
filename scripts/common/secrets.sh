# shellcheck shell=bash
# secrets.sh - Reads the keys in scripts/secrets.env (gitignored; copy scripts/secrets.env.example).
# Sourced by every runner.
#
# One NAME=value per line; blank lines and # comments are skipped, and quotes around a value are
# stripped. A variable that is already set wins over the file, so `WANDB_API_KEY=... bash ...`
# still overrides it. This only sets shell variables: each runner exports the ones its tools need.

_secrets_file="$(dirname "${BASH_SOURCE[0]}")/../secrets.env"
_secrets_skip='^[[:space:]]*(#|$)'
_secrets_entry='^[[:space:]]*([A-Za-z_][A-Za-z0-9_]*)=(.*)$'
_secrets_quoted='^"(.*)"$|^'"'"'(.*)'"'"'$'
if [[ -f "$_secrets_file" ]]; then
    _secrets_n=0
    while IFS= read -r _secrets_line || [[ -n "$_secrets_line" ]]; do
        _secrets_n=$((_secrets_n + 1))
        _secrets_line=${_secrets_line%$'\r'}
        if [[ "$_secrets_line" =~ $_secrets_skip ]]; then
            continue
        fi
        if [[ ! "$_secrets_line" =~ $_secrets_entry ]]; then
            # The line itself is not printed: it may hold a key.
            echo "WARNING: scripts/secrets.env line $_secrets_n is not NAME=value; skipped." >&2
            continue
        fi
        _secrets_name=${BASH_REMATCH[1]}
        _secrets_value=${BASH_REMATCH[2]}
        if [[ "$_secrets_value" =~ $_secrets_quoted ]]; then
            _secrets_value=${BASH_REMATCH[1]}${BASH_REMATCH[2]}
        fi
        if [[ -z "${!_secrets_name:-}" ]]; then
            printf -v "$_secrets_name" '%s' "$_secrets_value"
        fi
    done < "$_secrets_file"
fi
unset _secrets_file _secrets_skip _secrets_entry _secrets_quoted _secrets_n _secrets_line \
    _secrets_name _secrets_value

# Which CSCS key a URL takes. You set two: CSCS_SERVING_API_PERSONAL for api.inference.cscs.ch (the
# gateway without a rate limit, swissai_gateway_unlimited in configs/endpoints.json) and
# CSCS_SERVING_API for every other URL. The names the tools read are filled from these.

# cscs_key_name <url>: the name of the key that URL takes.
cscs_key_name() {
    case "$1" in
        https://api.inference.cscs.ch|https://api.inference.cscs.ch/*) echo CSCS_SERVING_API_PERSONAL ;;
        *) echo CSCS_SERVING_API ;;
    esac
}

# serving_key <url>: that key's value, empty if it is not set.
serving_key() {
    local name
    name=$(cscs_key_name "$1")
    printf '%s' "${!name:-}"
}

# export_endpoint_key <NAME> <url>: for a helper model (judge, simulated user) at <url>, exports NAME,
# the variable its tool reads. A CSCS gateway gets its key. Any other URL (a server of your own) gets no
# CSCS key: NAME keeps what it holds, else "local" -- left unset, the tool would fall back to a CSCS key
# (lm-eval's judges) or not run (LTB). Without a URL nothing changes.
export_endpoint_key() {
    case "$2" in
        https://api.inference.cscs.ch|https://api.inference.cscs.ch/*) ;;
        https://api.swissai.svc.cscs.ch|https://api.swissai.svc.cscs.ch/*) ;;
        "") return 0 ;;
        *) printf -v "$1" '%s' "${!1:-local}"; export "${1?}"; return 0 ;;
    esac
    local key
    key=$(cscs_key_name "$2")
    if [[ -z "${!key:-}" ]]; then
        echo "The model at $2 needs $key (environment or scripts/secrets.env)." >&2
        return 1
    fi
    printf -v "$1" '%s' "${!key}"
    export "${1?}"
}
