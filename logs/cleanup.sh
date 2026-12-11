cd "/Users/md.hamidhosen/Documents/Kaggle/ClimX- Extreme-aware climate model emulation/repo"
until grep -q DONE logs/v6c.log; do /bin/sleep 15; done
df -h . | tail -1
xargs rm -f < /private/tmp/claude-501/s/781126847919/scratchpad/dup_list.txt
rm -f submissions/analog_lite_k50* submissions/full_analog* submissions/full_cv370_land.npz submissions/v2_* submissions/v3_* submissions/v5_a*
rm -rf cache/exp_pred_* cache/full_v2 cache/fake_land cache/v5/v5_a cache/v5/v5_b cache/v5cv
df -h . | tail -1; echo CLEANED
