.PHONY: verify build serve bench clean

IMAGE ?= hy4-vllm-opt:sm120
MODEL_DIR ?= ./models/Hy4-flash-NVFP4-atakans
VLLM_CHECKOUT ?= .tmp/vllm

verify:
	py -3.15 verify.py $(VLLM_CHECKOUT)

build: verify
	docker build -t $(IMAGE) .

serve:
	IMAGE=$(IMAGE) MODEL_DIR=$(MODEL_DIR) bash serve.sh

bench:
	MODEL_DIR=$(MODEL_DIR) bash bench-ab.sh optimized

clean:
	rm -rf .tmp artifacts
