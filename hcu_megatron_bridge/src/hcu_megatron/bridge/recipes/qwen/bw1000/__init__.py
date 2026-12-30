# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""BW1000 recipes for Qwen models."""

from hcu_megatron.bridge.recipes.qwen.bw1000.qwen25_vl import (
    qwen25_vl_32b_sft_16gpu_bw1000_bf16_config,
    qwen25_vl_3b_sft_8gpu_bw1000_bf16_config,
    qwen25_vl_72b_sft_32gpu_bw1000_bf16_config,
    qwen25_vl_7b_sft_8gpu_bw1000_bf16_config,
)
from hcu_megatron.bridge.recipes.qwen.bw1000.qwen35 import (
    qwen35_text_0_8b_pretrain_8gpu_bw1000_bf16_config,
    qwen35_text_2b_pretrain_8gpu_bw1000_bf16_config,
    qwen35_text_4b_pretrain_8gpu_bw1000_bf16_config,
    qwen35_text_9b_pretrain_8gpu_bw1000_bf16_config,
    qwen35_text_27b_pretrain_32gpu_bw1000_bf16_config,
    qwen35_text_35b_a3b_pretrain_32gpu_bw1000_bf16_config,
    qwen35_text_122b_a10b_pretrain_128gpu_bw1000_bf16_config,
    qwen35_text_397b_a17b_pretrain_384gpu_bw1000_bf16_config,
)
from hcu_megatron.bridge.recipes.qwen.bw1000.qwen3_vl import (
    qwen3_vl_30b_a3b_pretrain_16gpu_bw1000_bf16_mock_config,
    qwen3_vl_30b_a3b_sft_16gpu_bw1000_bf16_config,
    qwen3_vl_32b_pretrain_16gpu_bw1000_bf16_mock_config,
    qwen3_vl_32b_sft_16gpu_bw1000_bf16_config,
    qwen3_vl_8b_pretrain_8gpu_bw1000_bf16_mock_config,
    qwen3_vl_8b_sft_8gpu_bw1000_bf16_config,
)
from hcu_megatron.bridge.recipes.qwen.bw1000.qwen35_vl import (
    qwen35_vl_2b_pretrain_8gpu_bw1000_bf16_config,
    qwen35_vl_2b_pretrain_8gpu_bw1000_bf16_mock_config,
    qwen35_vl_4b_pretrain_8gpu_bw1000_bf16_config,
    qwen35_vl_4b_pretrain_8gpu_bw1000_bf16_mock_config,
    qwen35_vl_9b_pretrain_8gpu_bw1000_bf16_config,
    qwen35_vl_9b_pretrain_8gpu_bw1000_bf16_mock_config,
    qwen35_vl_27b_pretrain_8gpu_bw1000_bf16_config,
    qwen35_vl_27b_pretrain_8gpu_bw1000_bf16_mock_config,
    qwen35_vl_35b_a3b_pretrain_16gpu_bw1000_bf16_config,
    qwen35_vl_35b_a3b_pretrain_16gpu_bw1000_bf16_mock_config,
    qwen35_vl_122b_a10b_pretrain_8gpu_bw1000_bf16_config,
    qwen35_vl_122b_a10b_pretrain_8gpu_bw1000_bf16_mock_config,
    qwen35_vl_397b_a17b_pretrain_32gpu_bw1000_bf16_config,
    qwen35_vl_397b_a17b_pretrain_32gpu_bw1000_bf16_mock_config,
)
from hcu_megatron.bridge.recipes.qwen.bw1000.qwen38 import (
    qwen38_text_2_4t_pretrain_128gpu_bw1000_bf16_test_config,
)


__all__ = [
    "qwen25_vl_3b_sft_8gpu_bw1000_bf16_config",
    "qwen25_vl_7b_sft_8gpu_bw1000_bf16_config",
    "qwen25_vl_32b_sft_16gpu_bw1000_bf16_config",
    "qwen25_vl_72b_sft_32gpu_bw1000_bf16_config",
    "qwen3_vl_8b_pretrain_8gpu_bw1000_bf16_mock_config",
    "qwen3_vl_8b_sft_8gpu_bw1000_bf16_config",
    "qwen3_vl_30b_a3b_pretrain_16gpu_bw1000_bf16_mock_config",
    "qwen3_vl_30b_a3b_sft_16gpu_bw1000_bf16_config",
    "qwen3_vl_32b_pretrain_16gpu_bw1000_bf16_mock_config",
    "qwen3_vl_32b_sft_16gpu_bw1000_bf16_config",
    "qwen35_text_0_8b_pretrain_8gpu_bw1000_bf16_config",
    "qwen35_text_2b_pretrain_8gpu_bw1000_bf16_config",
    "qwen35_text_4b_pretrain_8gpu_bw1000_bf16_config",
    "qwen35_text_9b_pretrain_8gpu_bw1000_bf16_config",
    "qwen35_text_27b_pretrain_32gpu_bw1000_bf16_config",
    "qwen35_text_35b_a3b_pretrain_32gpu_bw1000_bf16_config",
    "qwen35_text_122b_a10b_pretrain_128gpu_bw1000_bf16_config",
    "qwen35_text_397b_a17b_pretrain_384gpu_bw1000_bf16_config",
    "qwen35_vl_2b_pretrain_8gpu_bw1000_bf16_config",
    "qwen35_vl_2b_pretrain_8gpu_bw1000_bf16_mock_config",
    "qwen35_vl_4b_pretrain_8gpu_bw1000_bf16_config",
    "qwen35_vl_4b_pretrain_8gpu_bw1000_bf16_mock_config",
    "qwen35_vl_9b_pretrain_8gpu_bw1000_bf16_config",
    "qwen35_vl_9b_pretrain_8gpu_bw1000_bf16_mock_config",
    "qwen35_vl_27b_pretrain_8gpu_bw1000_bf16_config",
    "qwen35_vl_27b_pretrain_8gpu_bw1000_bf16_mock_config",
    "qwen35_vl_35b_a3b_pretrain_16gpu_bw1000_bf16_config",
    "qwen35_vl_35b_a3b_pretrain_16gpu_bw1000_bf16_mock_config",
    "qwen35_vl_122b_a10b_pretrain_8gpu_bw1000_bf16_config",
    "qwen35_vl_122b_a10b_pretrain_8gpu_bw1000_bf16_mock_config",
    "qwen35_vl_397b_a17b_pretrain_32gpu_bw1000_bf16_config",
    "qwen35_vl_397b_a17b_pretrain_32gpu_bw1000_bf16_mock_config",
    "qwen38_text_2_4t_pretrain_128gpu_bw1000_bf16_test_config",
]
