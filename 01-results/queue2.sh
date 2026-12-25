export PYTHONWARNINGS=ignore OMP_NUM_THREADS=4 LAYERS='[10,14,18,22,26]' PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
lane(){ for j in "$@"; do set -- $j; for t in 1 2 3; do python train.py $1 $2 > $1.$2.log 2>&1 && break; echo "FAIL $1 $2 try $t"; sleep 15; done; done; echo lane done; }
lane 'drift 0' 'drift 1' 'drift 2' &
lane 'random 1' 'probe 1' 'random 2' 'probe 2' &
wait; echo ALLDONE
