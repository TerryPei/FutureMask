#!/bin/bash

source ~/miniconda3/bin/activate csp

# 2. 强制 PATH 优先使用当前 Conda 环境的 bin
export PATH="$CONDA_PREFIX/bin:$PATH"

export TOKENIZERS_PARALLELISM=false

# Set the CUDA device to GPU 

export CUDA_VISIBLE_DEVICES=3

GEN_SCRIPT_PATH=generate.py
EVAL_SCRIPT_PATH=evaluate.py
DATA_DIR=MLBench
MODEL_CONFIG_PATH=configs/13b_model_configs_v1.6.yaml
gpu_num=1
ATTN_MASK_MODE=future  # or "future", "future_compressed"
COMPRESS_FUTURE=original
KV_MODE=new
HH_R=0.1
RECENT_R=0.1
MODEL=new_eval_t2i_${ATTN_MASK_MODE}_${COMPRESS_FUTURE}_13b_v1.6


# CLEVR-Change EgocentricNavigation SlideVQA nuscenes
# MMCoQA ImageNeedleInAHaystack TextNeedleInAHaystack WikiVQA
for dataset_name in ALFRED ActionLocalization ActionPrediction ActionSequence CLEVR-Change CharacterOrder CounterfactualInference DocVQA EgocentricNavigation GPR1200 IEdit ImageNeedleInAHaystack MMCoQA MovingAttribute MovingDirection MultiModalQA OCR-VQA ObjectExistence ObjectInteraction ObjectShuffle SceneTransition SlideVQA Spot-the-Diff StateChange TQA TextNeedleInAHaystack WebQA WikiVQA nuscenes; do # ALFRED ActionLocalization ActionPrediction ActionSequence CLEVR-Change CharacterOrder CounterfactualInference DocVQA EgocentricNavigation GPR1200 IEdit ImageNeedleInAHaystack MMCoQA MovingAttribute MovingDirection MultiModalQA OCR-VQA ObjectExistence ObjectInteraction ObjectShuffle SceneTransition SlideVQA Spot-the-Diff StateChange TQA TextNeedleInAHaystack WebQA WikiVQA nuscenes; do
    # Set batch size: max(int(batch_image/n_img),1)
    if [ ${dataset_name} = "MMCoQA" ] || [ ${dataset_name} = "NeedleInAHaystack" ] || [ ${dataset_name} = "GPR1200" ]
    then
        BATCH_SIZE=1
    else
        BATCH_SIZE=24 # to be 24
    fi

    mkdir -p logs/${model}

    # Start generating
    accelerate launch --config_file ./configs/accelerate_configs.yaml \
        --main_process_port 29541  \
        --num_machines 1 \
        --machine_rank 0 \
        --num_processes ${gpu_num} \
        --deepspeed_multinode_launcher standard \
        \
        ${GEN_SCRIPT_PATH} \
        --data_dir ${DATA_DIR} \
        --dataset_name ${dataset_name}  \
        --model_name ${MODEL} \
        --output_dir outputs \
        --batch-image ${BATCH_SIZE} \
        --model_configs ${MODEL_CONFIG_PATH} \
        --overwrite \
        --kv_mode ${KV_MODE} \
        --attention_mask_mode ${ATTN_MASK_MODE} \
        --compress_future ${COMPRESS_FUTURE} \

        >> logs/${model}/${dataset_name}.log

    # Start evaluating
    python ${EVAL_SCRIPT_PATH} \
        --data-dir ${DATA_DIR} \
        --dataset ${dataset_name} \
        --result-dir outputs/${MODEL} \
        >> logs/${model}/${dataset_name}.log

    # ############################## Combined to 1 image ###########################
    # # Start generating
    # accelerate launch --config_file ./configs/accelerate_configs.yaml \
    #     --main_process_port 29500  \
    #     --num_machines 1 \
    #     --machine_rank 0 \
    #     --num_processes ${gpu_num}  \
    #     --deepspeed_multinode_launcher standard \
    #     \
    #     ${GEN_SCRIPT_PATH} \
    #     --data_dir ${DATA_DIR} \
    #     --dataset_name ${dataset_name}  \
    #     --model_name ${model} \
    #     --output_dir outputs_combine_1 \
    #     --batch-image ${BATCH_SIZE} \
    #     --model_configs ${MODEL_CONFIG_PATH} \
    #     --overwrite \
    #     --combine_image 1 \
    #     > logs/${model}/${dataset_name}_combine_1.log

    # # Start evaluating
    # python ${EVAL_SCRIPT_PATH} \
    #     --data-dir ${DATA_DIR} \
    #     --dataset ${dataset_name} \
    #     --result-dir outputs_combine_1/${model} \
    #     >> logs/${model}/${dataset_name}_combine_1.log
done


# # dump score_all
# python score.py \
#     --result-dir outputs \
#     --models ${MODEL}  # models to eval