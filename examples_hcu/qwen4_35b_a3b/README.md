# Qwen4-35B-A3B

## Supported
| Task | Hardware | Recipe | Precision |
|:----:|----------|--------|-----------|
| SFT | BW1000, 64 GPUs | `qwen4_35b_a3b_sft_64gpu_bw1000_bf16_config` | BF16 Adam |
| SFT | BW1101, 16 GPUs | `qwen4_35b_a3b_sft_16gpu_bw1101_bf16_config` | BF16 Adam |
| SFT | BW1300, 16 GPUs | `qwen4_35b_a3b_sft_16gpu_bw1300_bf16_config` | BF16 Adam |


## 1、环境准备

### 1.1 [光源社区](https://developer.sourcefind.cn/servicelist)拉取HCU基础docker镜像

### 1.2 创建容器

参考命令如下（请按需修改，正确挂载工作目录，修改正确镜像名称）：

```shell
docker run -it \
       --name megatron-bridge_test \
       --shm-size=64G \
       --device=/dev/kfd \
       --device=/dev/mkfd \
       --device=/dev/dri \
       --cap-add=SYS_PTRACE \
       --security-opt seccomp=unconfined \
       --ulimit memlock=-1:-1 \
       --ipc=host \
       --network=host \
       --workdir=/workspace \
       --privileged \
       -v /opt/hyhal:/opt/hyhal:ro \
       -v /home:/home \
       REPOSITORY:TAG \
       /bin/bash
```

### 1.3 拉取代码仓

```shell
cd /workspace

git clone --recurse-submodules -b dev https://github.com/HYGON-AI/Megatron-bridge-das.git
```

### 1.4 安装依赖

```shell
cd /workspace/Megatron-bridge-das
pip install -r examples_hcu/requirements.txt
```

## 2、数据处理

### 2.1 sft

#### 数据集下载
```shell
MEGATRON_PATH=/workspace/Megatron-bridge-das
cd ${MEGATRON_PATH}
export PYTHONPATH=${MEGATRON_PATH}/src:${MEGATRON_PATH}/3rdparty/Megatron-LM:${PYTHONPATH:-}

modelscope download --dataset AI-ModelScope/Recap-DataComp-1B --local_dir /workspace/Recap-DataComp-1B data/preview_data/preview-00000-of-00001.parquet

img2dataset --url_list /workspace/Recap-DataComp-1B/data/preview_data/preview-00000-of-00001.parquet \
    --input_format parquet \
    --url_col url \
    --caption_col re_caption \
    --output_format webdataset \
    --output_folder /workspace/recap_webdataset \
    --processes_count 2 \
    --thread_count 8 \
    --save_additional_columns '["org_caption"]' \
    --image_size 512

python examples_hcu/data_preparation/rename_webdataset_uid32.py \
    --src-dir /workspace/recap_webdataset \
    --dst-dir /workspace/recap_webdataset_uid32

python tutorials/data/datacomp/prepare_datacomp_energon.py \
    --source-dir /workspace/recap_webdataset_uid32 \
    --output-dir /workspace/recap_webdataset_uid32/recap_energon \
    --maximum-samples 1000000 \
    --minimum-train-samples 1 \
    --max-samples-per-tar 10000 \
    --validation-fraction 0 \
    --num-workers 2
```

## 3、模型准备

```shell
pip install modelscope

modelscope download --model Qwen/Qwen4-35B-A3B --local_dir /workspace/Qwen4-35B-A3B
```

或者[点击链接](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B/files)，手动下载模型文件，上传至`/workspace`路径下。

## 4、启动任务

### 4.1 参数填写

（1）配置hostfile文件

进入`/workspace/Megatron-bridge-das/examples_hcu/qwen4_35b_a3b`，填写`hostfile`文件，示例如下（多个节点填写多行）

```shell
127.0.0.1
127.0.0.2
```

可以填写节点ip或者节点主机名。

（2）根据任务填写脚本变量并执行

#### sft
```shell
docker exec -it "your container name" bash
cd /workspace/Megatron-bridge-das/examples_hcu/qwen4_35b_a3b

PORT=${PORT:-12345} # Set the SSH port by running /usr/sbin/sshd -p <port> inside the Docker container on each node. For example: /usr/sbin/sshd -p 12345
DATA_PATH=${DATA_PATH:-/path/to/recap_energon}
export LOCAL_HF_PATH=${LOCAL_HF_PATH:-/path/to/Qwen4-35B-A3B}
LOCAL_CORE_PATH=${LOCAL_CORE_PATH:-/path/to/Qwen4-35B-A3B-core-vl}

./train_qwen4_35b_a3b_sft.sh <RECIPE> <MODE> [HOSTFILE] [NODES]

RECIPE: SUPPORTED_RECIPES in train_qwen4_35b_a3b_sft.sh
MODE: dryrun or sft # 配置dryrun时不需要再跟HOSTFILE和NODES参数
HOSTFILE: path to hostfile
NODES: The number of nodes you use
```
