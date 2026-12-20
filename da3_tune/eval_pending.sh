#!/bin/bash
# Launch (in parallel, round-robin over the given GPUs) an eval for every ckpt_*_{best,final}.pt of a FINISHED run that has no metrics json yet.
cd /data/dc-projects/roadbev_repro/RoadBEV; export PYTHONPATH=/data/dc-projects/roadbev_repro/third_party/da3/src:.
O=../da3_tune_out; GPUS=(${@:-3}); i=0
for f in $O/ckpt_*_final.pt; do
  tag=$(basename $f _final.pt); tag=${tag#ckpt_}
  for k in best final; do
    name=${tag}_$k; [ -f $O/metrics_tuned_$name.json ] && continue; pgrep -f "name tuned_$name\$" >/dev/null && continue
    mode=${tag%%_*}; res=504; [[ $tag == *952* ]] && res=952; eb=16; [ $res = 952 ] && eb=4
    DA3_RES=$res CUDA_VISIBLE_DEVICES=${GPUS[$((i % ${#GPUS[@]}))]} nohup ../.venv_da3/bin/python da3_tune/eval.py --mode $mode --ckpt $O/ckpt_$name.pt --eb $eb --name tuned_$name > $O/stdout_eval_$name.txt 2>&1 &
    echo launched $name mode $mode res $res; i=$((i+1))
  done
done; wait
