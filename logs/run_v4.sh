cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
until PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.full_v2 v4_rc1 tf=ghgso2 tmode=monthly K=100 Kp=200 vscale=True tw=0.5 rct=1 rcp=1 block=400 workers=4; do echo RETRY; sleep 10; done
PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.assemble submit v4_rc1 && echo V4 ASSEMBLED
