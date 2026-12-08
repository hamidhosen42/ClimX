cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
run() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.exp "$@" 2>&1 | grep -E "score|Error|Traceback" ; }
run ssp126 tf=ghgso2 tmode=feat pmode=feat K=50 Kp=150 tag=g_f50
run ssp370 tf=ghgso2 tmode=feat pmode=feat K=50 Kp=150 tag=g_f50
echo QUEUE4 DONE
