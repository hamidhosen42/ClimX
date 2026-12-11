cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
n=0; until PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.v5 run v6_c K=220 Kp=300 rct=0.5 rcp=0.5 same=0.6 resid=1 tshrink=0.9 tw=0.3 qdm=1 qs=0.8 qc=0.5 wd=1.0 pw=0 block=500 workers=5; do n=$((n+1)); [ $n -ge 5 ] && exit 1; echo RETRY; /bin/sleep 5; done
PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.assemble submit v6_c && echo ASSEMBLED
