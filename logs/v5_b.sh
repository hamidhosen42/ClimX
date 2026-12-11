cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
until grep -q "V5D DONE" logs/v5d.log; do sleep 10; done
BEST=$(python3 - <<'PY'
import re,collections
s=collections.defaultdict(list)
for l in open("logs/v5d.log"):
    m=re.match(r"(ssp\d+) (Q_\S+) \| ([-\d.]+)",l)
    if m: s[m.group(2)].append(float(m.group(3)))
b=max((k for k in s if len(s[k])==3),key=lambda k:sum(s[k]))
q,c=re.match(r"Q_s(\d+)_c(\d+)",b).groups()
print(f"qs={int(q)/10} qc={int(c)/10}")
PY
)
echo "BEST $BEST"
n=0; until PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.v5 run v5_b K=180 Kp=300 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.95 qdm=1 $BEST block=500 workers=5; do n=$((n+1)); [ $n -ge 5 ] && exit 1; echo RETRY; sleep 5; done
PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.assemble submit v5_b && echo ASSEMBLED
