cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
run() { PYTHONPATH=. .venv/bin/python -W ignore -m climx_lab.exp "$@" 2>&1 | grep -E "score|Error|Traceback" ; }
for h in ssp370 ssp126; do
  run $h tag=base
  run $h tmode=monthly tag=mon
  run $h tmode=monthly vscale=True tag=monv
  run $h tmode=monthly vscale=True pmode=mscale tag=monvp
  run $h tmode=monthly vscale=True pmode=qdm tag=monvq
done
echo QUEUE1 DONE
