# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import torch

from spyre_inference.v1.worker.spyre.nnpa_draft_speculator import (
    _torch_prepare_prefill_inputs,
)


def test_prefill_inputs_accepted_rejected_and_correction():
    input_buffers = SimpleNamespace(
        query_start_loc=torch.zeros(4, dtype=torch.int32),
        seq_lens=torch.zeros(3, dtype=torch.int32),
    )
    input_batch = SimpleNamespace(
        num_reqs=2,
        num_tokens=3,
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([5, 7], dtype=torch.int32),
        idx_mapping=torch.tensor([0, 1]),
        input_ids=torch.tensor([10, 11, 12]),
        positions=torch.tensor([3, 4, 5]),
    )
    expanded_ids = torch.zeros(5, dtype=torch.int32)
    expanded_positions = torch.zeros(5, dtype=torch.int64)
    last_token_indices = torch.zeros(3, dtype=torch.int64)

    total = _torch_prepare_prefill_inputs(
        input_buffers,
        input_batch,
        last_sampled=torch.tensor([99, 98]),
        num_rejected=torch.tensor([0, 1]),
        expanded_input_ids=expanded_ids,
        expanded_positions=expanded_positions,
        last_token_indices=last_token_indices,
        max_num_reqs=3,
        max_model_len=100,
    )

    assert total == 5
    # Request 0: two accepted tokens followed by the correction token.
    assert expanded_ids[:3].tolist() == [10, 11, 99]
    assert expanded_positions[:3].tolist() == [3, 4, 5]
    # Request 1: the rejected token is replaced by the correction token, and
    # the trailing rejected slot is zeroed.
    assert expanded_ids[3:5].tolist() == [98, 0]
    assert expanded_positions[3:5].tolist() == [5, 6]
    assert last_token_indices.tolist() == [2, 3, 0]
    assert input_buffers.query_start_loc.tolist() == [0, 3, 5, 5]
    assert input_buffers.seq_lens.tolist() == [6, 8, 0]
