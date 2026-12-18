#!/bin/sh
# run.sh MODEL [EXERCISE...]: Aider's polyglot Python exercises through claude-qwen4 with Basalt alias MODEL.
# One line per exercise in results/MODEL.tsv: exercise, pass (1/0), seconds, turns.
# The model sees instructions, stub and tests (it may run them); grading reruns the ORIGINAL test file.
# ponytail: one sample per exercise at the model's default temperature; a 2-3 exercise gap is noise, rerun to tighten.
M=$1; shift
SRC=${SRC:-$PWD/polyglot-benchmark/python/exercises/practice}   # git clone https://github.com/Aider-AI/polyglot-benchmark
R=$PWD/results; mkdir -p "$R"
[ $# -gt 0 ] || set -- $(ls "$SRC")
for ex in "$@"; do
  mod=$(echo "$ex" | tr - _)
  W=$(mktemp -d)
  cp -r "$SRC/$ex/." "$W/" && rm -rf "$W/.meta" "$W/.approaches"     # .meta holds the reference solution
  t0=$(date +%s)
  (cd "$W" && QWEN4_MODEL=$M timeout 1200 claude-qwen4 -p "Solve the exercise in this folder. Read .docs/ (instructions.md, plus instructions.append.md if present), then implement it in $mod.py, keeping the names the tests import. Standard library only. Do not edit ${mod}_test.py. Run the tests with: python3 -m unittest -q ${mod}_test" \
     --output-format json --max-turns 40 \
     --allowedTools Read Edit Write Glob Grep "Bash(python3:*)" "Bash(python:*)" "Bash(ls:*)" "Bash(cat:*)" \
     > "$R/$M.$ex.json" 2>&1)
  secs=$(( $(date +%s) - t0 ))
  cp "$SRC/$ex/${mod}_test.py" "$W/"
  (cd "$W" && timeout 120 python3 -m unittest -q "${mod}_test" > "$R/$M.$ex.test" 2>&1) && ok=1 || ok=0
  turns=$(tail -1 "$R/$M.$ex.json" | python3 -I -c 'import json,sys;print(json.load(sys.stdin).get("num_turns","?"))' 2>/dev/null || echo "?")   # claude prints warnings before the JSON line
  printf '%s\t%s\t%s\t%s\n' "$ex" "$ok" "$secs" "$turns" | tee -a "$R/$M.tsv"
  rm -rf "$W"
done
