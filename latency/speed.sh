
export TOKENIZERS_PARALLELISM=false
# Set the CUDA device to GPU 1
export CUDA_VISIBLE_DEVICES=1

SPEED_SCRIPT_PATH=latency/speed.py
python ${SPEED_SCRIPT_PATH}