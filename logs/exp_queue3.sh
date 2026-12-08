cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
run() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.exp "$@" 2>&1 | grep -E "score|Error|Traceback" ; }
run ssp126 tf=ghgso2 tmode=monthly K=50 Kp=150 aw=0.5 tag=g_m50_aw05
run ssp370 tf=ghgso2 tmode=monthly K=50 Kp=150 aw=0.5 tag=g_m50_aw05
echo QUEUE3 DONE
