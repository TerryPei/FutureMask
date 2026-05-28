#!/bin/bash
GPUS=$1
PY_ARGS=${@:2}

MASTER_PORT=29500
N=1
DIST="-m"
DIST_ARGS=""
if [ ${GPUS} -gt 8 ]
then
    echo "multi machine"
    N=$((${GPUS} / 8))
    DIST="-d AllReduce"
    GPUS=8
    DIST_ARGS="--nnodes=\${WORLD_SIZE} --node_rank=\${RANK} --master_addr=\${MASTER_ADDR}"
fi


PID='sensecabin-a800'
RID='N3lS.Ii.I60'

set -x

srun \
    -j mem_attn \
    -p ${PID} \
    --workspace-id sensecabin \
    -r ${RID}.${GPUS} \
    -f PyTorch \
    ${DIST} \
    -N ${N} \
    -o ./train.log \
    --container-image registry.cn-sh-01.sensecore.cn/mlmrd-ccr/polys_env:b240710_tf4390 \
    --container-mounts 17efed9f-1d96-11ef-87f4-02759e86b8ea:/mnt/afs \
    bash -c \
    "cd ${PWD} && source /mnt/afs/huangtao3/env.sh && MASTER_PORT=$MASTER_PORT PYTHONWARNINGS=ignore PYTHONPATH=$PWD:$PYTHONPATH python -m torch.distributed.launch --use-env --nproc_per_node=${GPUS} ${DIST_ARGS} tools/train.py -c ${CONFIG} --model ${MODEL} ${PY_ARGS}"
