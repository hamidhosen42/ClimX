cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
run() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.exp "$@" 2>&1 | grep -E "score|Error|Traceback" ; }
run ssp126 tf=ghgso2 tmode=monthly K=100 Kp=200 tag=g_m100
run ssp370 tf=ghgso2 tmode=monthly K=100 Kp=200 tag=g_m100
run ssp126 tf=ghgso2 tmode=monthly vscale=True K=100 Kp=200 tag=g_mv100
run ssp370 tf=ghgso2 tmode=monthly vscale=True K=100 Kp=200 tag=g_mv100
echo QUEUE6 DONE
