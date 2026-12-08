cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
run() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.exp "$@" 2>&1 | grep -E "score|Error|Traceback" ; }
run ssp126 tag=base126
run ssp126 tf=ghgso2 tmode=monthly K=50 Kp=150 tag=g_m50
run ssp370 tf=ghgso2 tmode=monthly K=50 Kp=150 tag=g_m50
run ssp126 tf=ghgso2 tmode=monthly K=150 Kp=150 tag=g_m150
run ssp370 tf=ghgso2 tmode=monthly K=150 Kp=150 tag=g_m150
echo QUEUE2 DONE
