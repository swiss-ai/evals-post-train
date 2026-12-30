#!/bin/bash
# Run as root in the sandbox. $1 names the theorem. Stdin holds the original Main.lean.
set -eu
stop_agent() { pkill -KILL -u agent || [ "$?" -eq 1 ]; }  # 1 means no matching process
# Preserve the exact file over OpenSandbox's line-based stdout.
verdict() { echo "$1"; base64 submitted.lean; exit 0; }

install -d -m 700 /judge
cd /judge
stop_agent
cat > Main.lean
cat > comparator.json <<EOF
{"challenge_module":"Main", "solution_module":"Main", "theorem_names":["$1"],
 "permitted_axioms":["propext","Quot.sound","Classical.choice"]}
EOF

# Export the theorem, allowed axioms and Lean 4.36's builtinTargets and primitiveTargets (Lake/CLI/Check.lean).
set -- "$1" propext Quot.sound Classical.choice Quot Quot.mk Quot.lift Quot.ind \
    Nat Nat.add Nat.sub Nat.mul Nat.pow Nat.gcd Nat.div Nat.mod Nat.beq Nat.ble Nat.land Nat.lor Nat.xor \
    Nat.shiftLeft Nat.shiftRight String String.ofList String.mk Char Char.ofNat List \
    eagerReduce optParam autoParam semiOutParam outParam
# shellcheck disable=SC2016
compile='lean -o Main.olean Main.lean >&2 && LEAN_PATH=. leanexport Main -- "$@"'
bash -c "$compile" export "$@" > challenge.export 2> challenge.log || { cat challenge.log >&2; exit 2; }

# Read and compile as the agent. Main.lean may be a symlink and Lean can run programs while compiling.
runuser -u agent -- sh -c 'if cd /workspace && [ -f Main.lean ] && [ -r Main.lean ]; then cat Main.lean; fi' > submitted.lean
[ -s submitted.lean ] || verdict rejected
install -d -o agent /solution
install -m 644 submitted.lean /solution/Main.lean
code=0
(cd /solution && runuser -u agent -- timeout -k 5 600 bash -c "$compile" export "$@") \
    > solution.export 2> solution.log || code=$?
# Comparator reads the export twice. End any processes that could still write to it.
stop_agent
if [ "$code" -ne 0 ]; then
    echo "Could not compile or export the proof (exit $code)." >&2
    tail -c 2000 solution.log >&2
    verdict rejected
fi

lake comparator --challenge-from-export=challenge.export --solution-from-export=solution.export \
    --inadvisably-no-sandbox > verdict.log 2>&1 || code=$?
tail -n 1 verdict.log | tail -c 2000 >&2
if [ "$code" -eq 0 ]; then verdict proved; fi
# Lake returns 1 for a rejection, but also when it fails to start the kernel or the kernel is killed.
if [ "$code" -ne 1 ] || grep -Eq '^Error while interacting with|^error: Lean default exited with ([2-9]|[1-9][0-9])' verdict.log; then
    exit 2
fi
verdict rejected
