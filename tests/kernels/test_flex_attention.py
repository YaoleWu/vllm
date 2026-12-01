# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Integration tests for FlexAttention backend vs default backend."""

import pytest
import torch

from tests.utils import set_random_seed
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
    create_standard_kv_cache_spec,
    create_vllm_config,
    registered_attention_layers,
)
from vllm.config import AttentionConfig
from vllm.model_executor.layers.attention import Attention
from vllm.v1.attention.backends.flex_attention import (
    BlockSparsityHint,
    FlexAttentionImpl,
    FlexAttentionMetadata,
    FlexAttentionMetadataBuilder,
    physical_to_logical_mapping,
)

from ..models.utils import check_embeddings_close, check_logprobs_close


@pytest.mark.parametrize(
    ("uses_paged_kv", "expected"),
    [
        (True, (16, 16)),
        (False, (128, 128)),
    ],
)
def test_flex_attention_default_block_sizes(
    uses_paged_kv: bool,
    expected: tuple[int, int],
):
    block_sizes = FlexAttentionMetadataBuilder._get_block_sizes(
        AttentionConfig(),
        cache_block_size=16,
        uses_paged_kv=uses_paged_kv,
    )
    assert block_sizes == expected


def test_flex_attention_explicit_block_sizes_override_encoder_defaults():
    block_sizes = FlexAttentionMetadataBuilder._get_block_sizes(
        AttentionConfig(
            flex_attn_q_block_size=64,
            flex_attn_kv_block_size=32,
        ),
        cache_block_size=16,
        uses_paged_kv=False,
    )
    assert block_sizes == (64, 32)


@pytest.mark.parametrize("cache_block_size", [576, 1024])
def test_flex_attention_hybrid_block_size_gets_bounded_kernel_tile(
    cache_block_size: int,
):
    """Hybrid models align the KV block to large multiples of 16, which the
    kernel must cover with a bounded power-of-2 tile to fit in shared memory."""
    from vllm.v1.attention.backends.flex_attention import get_kernel_options

    q_block_size, kv_block_size = FlexAttentionMetadataBuilder._get_block_sizes(
        AttentionConfig(),
        cache_block_size=cache_block_size,
        uses_paged_kv=True,
    )
    assert kv_block_size == cache_block_size

    query = torch.empty(0, dtype=torch.bfloat16)
    block_n = get_kernel_options(query, q_block_size, kv_block_size, True)["BLOCK_N"]
    assert block_n == 64


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
def test_flex_attention_full_cudagraphs(vllm_runner):
    """Test the numerics for flex attention full cudagraphs support."""
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    seed = 42
    max_tokens = 24
    num_logprobs = 5
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
    ]

    # Run with flex attention eager
    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=True,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_flex:
        output_eager = llm_flex.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    # Run with flex attention compiled
    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=False,
        gpu_memory_utilization=0.85,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_default:
        output_compile = llm_default.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=output_eager,
        outputs_1_lst=output_compile,
        name_0="eager",
        name_1="compile",
    )


def windowed_causal_mask_mod(b, h, q_idx, kv_idx):
    return (kv_idx <= q_idx) & (q_idx - kv_idx < 4)


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
def test_flex_attention_custom_mask_full_cudagraphs(vllm_runner, monkeypatch):
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    monkeypatch.setattr(
        Attention,
        "logical_mask_mod",
        staticmethod(windowed_causal_mask_mod),
        raising=False,
    )

    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    seed = 42
    max_tokens = 24
    num_logprobs = 5
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
    ]

    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=True,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_eager:
        output_eager = llm_eager.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=False,
        gpu_memory_utilization=0.85,
        compilation_config={
            "cudagraph_mode": "FULL",
            "cudagraph_capture_sizes": [4],
        },
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_cudagraph:
        output_cudagraph = llm_cudagraph.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=output_eager,
        outputs_1_lst=output_cudagraph,
        name_0="eager",
        name_1="cudagraph",
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
def test_flex_attention_vs_default_backend(vllm_runner):
    """Test that FlexAttention produces the same outputs as the default backend.

    This test compares the outputs from the FlexAttention backend with
    the default backend, ensuring they are similar when using the same seed.
    """
    model_name = "Qwen/Qwen2.5-1.5B-Instruct"
    seed = 42
    max_tokens = 24
    num_logprobs = 5
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
    ]

    # Run with flex attention
    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=True,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_flex:
        output_flex = llm_flex.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    # Run with default backend
    set_random_seed(seed)
    with vllm_runner(
        model_name,
        runner="generate",
        tensor_parallel_size=1,
        num_gpu_blocks_override=128,
        enforce_eager=True,
        gpu_memory_utilization=0.85,
    ) as llm_default:
        output_default = llm_default.generate_greedy_logprobs(
            prompts, max_tokens, num_logprobs
        )

    check_logprobs_close(
        outputs_0_lst=output_flex,
        outputs_1_lst=output_default,
        name_0="flex",
        name_1="default",
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
def test_flex_attention_hybrid_vs_default_backend(vllm_runner):
    """Hybrid models align the KV block size to a non-power-of-2 multiple of
    16, which FlexAttention must run and match the default backend on."""
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
    ]
    outputs = []
    for backend_kwargs in (
        {"attention_config": {"backend": "FLEX_ATTENTION"}},
        {"gpu_memory_utilization": 0.85},
    ):
        with vllm_runner(
            "tiiuae/Falcon-H1-0.5B-Base",
            runner="generate",
            enable_chunked_prefill=True,
            **backend_kwargs,
        ) as llm:
            outputs.append(llm.generate_greedy_logprobs(prompts, 24, 5))

    check_logprobs_close(
        outputs_0_lst=outputs[0],
        outputs_1_lst=outputs[1],
        name_0="flex",
        name_1="default",
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
def test_encoder_flex_attention_vs_default_backend(vllm_runner):
    """Test that FlexAttention produces the same outputs as the default backend.

    This test compares the outputs from the FlexAttention backend with
    the default backend for encoder models.
    """
    model_name = "BAAI/bge-base-en-v1.5"
    # Exercise packed sequence boundaries inside 128-token FlexAttention
    # blocks, including sequences that span more than one block.
    prompts = [
        "hello " * 120,
        "world " * 130,
        "attention " * 254,
    ]

    # Run with flex attention
    with vllm_runner(
        model_name,
        runner="pooling",
        dtype=torch.bfloat16,
        tensor_parallel_size=1,
        max_model_len=384,
        enforce_eager=True,
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as llm_flex:
        flex_outputs = llm_flex.embed(prompts)

    # Run with default backend
    with vllm_runner(
        model_name,
        runner="pooling",
        dtype=torch.bfloat16,
        tensor_parallel_size=1,
        max_model_len=384,
        enforce_eager=True,
    ) as llm_default:
        default_outputs = llm_default.embed(prompts)

    check_embeddings_close(
        embeddings_0_lst=flex_outputs,
        embeddings_1_lst=default_outputs,
        name_0="flex",
        name_1="default",
        tol=1e-2,
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
def test_block_mask_direct_vs_slow_path():
    """Test that direct path block mask is a superset of slow path.

    The direct path may include extra blocks for performance (over-estimation),
    but must include all blocks that the slow path determines are necessary.
    """
    device = torch.device("cuda")

    vllm_config = create_vllm_config(
        model_name="Qwen/Qwen2.5-1.5B-Instruct", block_size=16, max_model_len=1024
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)

    # Use a mixed batch that will create groups spanning multiple sequences
    batch_spec = BatchSpec(
        seq_lens=[35, 64, 128, 256], query_lens=[33, 5, 32, 64], name="test_mixed_batch"
    )

    common_attn_metadata = create_common_attn_metadata(
        batch_spec, vllm_config.cache_config.block_size, device
    )

    with registered_attention_layers(vllm_config, ["layer"]):
        builder = FlexAttentionMetadataBuilder(
            kv_cache_spec, ["layer"], vllm_config, device
        )

    metadata_direct = builder.build(
        common_prefix_len=0, common_attn_metadata=common_attn_metadata
    )
    builder.direct_build = False
    metadata_slow = builder.build(
        common_prefix_len=0, common_attn_metadata=common_attn_metadata
    )

    assert metadata_direct.block_mask is not None
    assert metadata_slow.block_mask is not None

    # Extract block indices for comparison, B, H are the same
    direct_indices = metadata_direct.block_mask.kv_indices[0, 0]
    slow_indices = metadata_slow.block_mask.kv_indices[0, 0]
    direct_num = metadata_direct.block_mask.kv_num_blocks[0, 0]
    slow_num = metadata_slow.block_mask.kv_num_blocks[0, 0]

    # main test: every block needed by slow path must be in direct path
    num_groups = direct_num.shape[0]
    all_contained = True
    missing_details = []

    for group_idx in range(num_groups):
        direct_blocks = set(direct_indices[group_idx, : direct_num[group_idx]].tolist())
        slow_blocks = set(slow_indices[group_idx, : slow_num[group_idx]].tolist())

        missing_blocks = slow_blocks - direct_blocks
        if missing_blocks:
            all_contained = False
            missing_details.append(
                f"Group {group_idx}: missing {sorted(missing_blocks)}"
            )

    assert all_contained, (
        "Direct path is missing blocks required by slow path:\n"
        + "\n".join(missing_details)
    )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
@pytest.mark.parametrize("direct_build", [True, False])
@torch.inference_mode()
def test_flex_attention_request_count_changes_reuse_compiled_graph(direct_build):
    """Request-count changes preserve attention results and compiled graph reuse."""
    from torch._dynamo.testing import CompileCounterWithBackend
    from torch.nn.attention.flex_attention import flex_attention

    from vllm.v1.attention.backends.flex_attention import get_kernel_options

    torch.manual_seed(42)
    device = torch.device("cuda")
    config = create_vllm_config(
        model_name="Qwen/Qwen3-0.6B",
        max_model_len=128,
        num_gpu_blocks=40,
        max_num_seqs=8,
        max_num_batched_tokens=128,
    )
    with registered_attention_layers(config, ["layer"]):
        builder = FlexAttentionMetadataBuilder(
            create_standard_kv_cache_spec(config), ["layer"], config, device
        )
    builder.direct_build = direct_build
    query = torch.randn(1, 2, 32, 64, device=device)
    key = torch.randn(1, 2, 640, 64, device=device)
    value = torch.randn_like(key)
    kernel_options = get_kernel_options(query, 16, 16, direct_build)
    counter = CompileCounterWithBackend("inductor")
    compiled_attention = torch.compile(flex_attention, backend=counter, fullgraph=True)

    def build_metadata(num_reqs):
        # Keep Q/K tensor and block-mask sizes fixed to isolate request counts.
        common = create_common_attn_metadata(
            BatchSpec(seq_lens=[64] * num_reqs, query_lens=[32 // num_reqs] * num_reqs),
            16,
            device,
            max_block_idx=40,
        )
        common.block_table_tensor.copy_(
            torch.arange(1, num_reqs * 4 + 1, device=device).view(num_reqs, 4)
        )
        return builder.build(0, common)

    def attend(metadata):
        return compiled_attention(
            query,
            key,
            value,
            block_mask=metadata.block_mask,
            kernel_options=kernel_options,
        )

    def reference(num_reqs):
        query_len = 32 // num_reqs
        q_idx = torch.arange(32, device=device)[:, None]
        kv_idx = torch.arange(640, device=device)[None, :]
        request = q_idx // query_len
        logical_q = q_idx % query_len + 64 - query_len
        logical_kv = kv_idx - (request * 4 + 1) * 16
        mask = (logical_kv >= 0) & (logical_kv <= logical_q)
        return torch.nn.functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask
        )

    for num_reqs in (4, 2, 1, 8, 1):
        metadata = build_metadata(num_reqs)
        torch.testing.assert_close(
            attend(metadata), reference(num_reqs), atol=1e-4, rtol=1e-4
        )
    assert counter.frame_count == 1

    if direct_build:
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = attend(metadata)
        for num_reqs in (8, 2, 1):
            metadata = build_metadata(num_reqs)
            graph.replay()
            torch.testing.assert_close(
                output, reference(num_reqs), atol=1e-4, rtol=1e-4
            )


def _make_prefixlm_metadata(
    seq_lens: list[int],
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None,
    sliding_window: int | None,
    direct_build: bool,
) -> FlexAttentionMetadata:
    device = torch.device("cuda")
    block_size = 16
    num_blocks = 32
    num_tokens = sum(seq_lens)
    max_seq_len = max(seq_lens)
    query_start_loc_cpu = torch.tensor(
        [0, *torch.cumsum(torch.tensor(seq_lens), dim=0).tolist()]
    )
    seq_lens_tensor = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    block_table = torch.zeros(
        len(seq_lens),
        (max_seq_len + block_size - 1) // block_size,
        dtype=torch.int32,
        device=device,
    )
    next_page = 1
    slot_mapping = []
    for req_idx, seq_len in enumerate(seq_lens):
        num_pages = (seq_len + block_size - 1) // block_size
        pages = torch.arange(
            next_page, next_page + num_pages, dtype=torch.int32, device=device
        )
        block_table[req_idx, :num_pages] = pages
        slots = pages[:, None] * block_size + torch.arange(block_size, device=device)
        slot_mapping.extend(slots.flatten()[:seq_len].tolist())
        next_page += num_pages

    num_q_blocks = (num_tokens + block_size - 1) // block_size
    metadata = FlexAttentionMetadata(
        causal=True,
        num_actual_tokens=num_tokens,
        max_query_len=max(seq_lens),
        query_start_loc=query_start_loc_cpu.to(device),
        query_start_loc_cpu=query_start_loc_cpu,
        max_seq_len=max_seq_len,
        seq_lens=seq_lens_tensor,
        block_table=block_table,
        slot_mapping=torch.tensor(slot_mapping, device=device),
        total_cache_tokens=num_blocks * block_size,
        block_size=block_size,
        max_possible_sequence_length=512,
        num_reqs=len(seq_lens),
        physical_to_logical=physical_to_logical_mapping(
            block_table, seq_lens_tensor, block_size, num_blocks
        ),
        decode_offset=torch.zeros(len(seq_lens), dtype=torch.int32, device=device),
        num_blocks_per_seq=torch.tensor(
            [(seq_len + block_size - 1) // block_size for seq_len in seq_lens],
            dtype=torch.int32,
            device=device,
        ),
        persistent_kv_indices=torch.full(
            (num_q_blocks, 512), -1, dtype=torch.int32, device=device
        ),
        persistent_kv_num_blocks=torch.zeros(
            num_q_blocks, dtype=torch.int32, device=device
        ),
        persistent_doc_ids=torch.zeros(num_tokens, dtype=torch.int32, device=device),
        direct_build=direct_build,
        q_block_size=block_size,
        kv_block_size=block_size,
        sliding_window=sliding_window,
        mm_prefix_range=mm_prefix_range,
    )
    metadata.block_mask = (
        metadata._build_block_mask_direct()
        if direct_build
        else metadata.build_block_mask()
    )
    return metadata


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize(
    ("seq_lens", "mm_prefix_range", "sliding_window"),
    [
        ([264], {0: [(4, 259)]}, None),
        ([264, 80], {0: [(4, 259)]}, None),
        ([264], {0: [(4, 259)]}, 32),
        ([264], None, None),
    ],
    ids=("prefix", "mixed_batch", "sliding_prefix", "ordinary_causal"),
)
@torch.inference_mode()
def test_flex_attention_direct_prefixlm_pages(
    seq_lens, mm_prefix_range, sliding_window
):
    """Direct page pruning retains every span allowed by the full mask."""
    device = torch.device("cuda")
    torch.manual_seed(0)
    num_tokens = sum(seq_lens)
    num_heads, num_kv_heads, head_size = 8, 2, 128
    query = torch.randn(
        num_tokens, num_heads, head_size, device=device, dtype=torch.float32
    )
    key = torch.randn(
        num_tokens, num_kv_heads, head_size, device=device, dtype=torch.float32
    )
    value = torch.randn_like(key)
    direct = _make_prefixlm_metadata(
        seq_lens, mm_prefix_range, sliding_window, direct_build=True
    )
    reference = _make_prefixlm_metadata(
        seq_lens, mm_prefix_range, sliding_window, direct_build=False
    )

    kv_storage = torch.zeros(
        32, 16, num_kv_heads, 2 * head_size, device=device, dtype=torch.float32
    )
    flat_storage = kv_storage.view(32 * 16, num_kv_heads, 2 * head_size)
    flat_storage[direct.slot_mapping, :, :head_size] = key
    flat_storage[direct.slot_mapping, :, head_size:] = value
    kv_cache = kv_storage.transpose(1, 2)
    impl = FlexAttentionImpl(
        num_heads, head_size, head_size**-0.5, num_kv_heads, None, None, "auto"
    )
    out_direct, out_reference = torch.empty_like(query), torch.empty_like(query)
    impl.forward(None, query, key, value, kv_cache, direct, out_direct)
    impl.forward(None, query, key, value, kv_cache, reference, out_reference)

    torch.testing.assert_close(out_direct, out_reference, atol=3e-4, rtol=3e-4)


def test_physical_to_logical_mapping_handles_reused_blocks():
    """Regression test: reused physical blocks map to the latest logical block.

    For sliding-window / hybrid attention layers, physical KV-cache blocks can be
    reused over time. The inverse mapping must therefore select the latest
    logical block index for a physical block id.
    """
    # Padding should not make physical block 0 look live.
    block_table = torch.tensor([[6, 0, 0, 0]], dtype=torch.int32)
    seq_lens = torch.tensor([1 * 16], dtype=torch.int32)  # only 1 block valid
    out = physical_to_logical_mapping(
        block_table=block_table, seq_lens=seq_lens, block_size=16, total_blocks=10
    )
    assert out[0, 0].item() == -1
    assert out[0, 6].item() == 0

    # If a physical block id appears multiple times (block reuse), mapping should
    # point to the latest logical block index.
    block_table2 = torch.tensor([[2, 2, 5]], dtype=torch.int32)
    seq_lens2 = torch.tensor([3 * 16], dtype=torch.int32)
    out2 = physical_to_logical_mapping(
        block_table=block_table2, seq_lens=seq_lens2, block_size=16, total_blocks=8
    )
    assert out2[0, 2].item() == 1


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA not available",
)
def test_block_sparsity_hint_prunes_blocks():
    """Test that BlockSparsityHint prunes KV blocks from the direct build path.

    Uses a hint that only keeps the diagonal (q_block == kv_block) to verify
    that off-diagonal blocks are excluded from the resulting BlockMask.
    """
    device = torch.device("cuda")

    vllm_config = create_vllm_config(
        model_name="facebook/opt-125m",
        block_size=16,
        max_model_len=1024,
    )
    kv_cache_spec = create_standard_kv_cache_spec(vllm_config)

    batch_spec = BatchSpec(
        seq_lens=[256],
        query_lens=[256],
        name="test_sparsity_hint",
    )

    common_attn_metadata = create_common_attn_metadata(
        batch_spec, vllm_config.cache_config.block_size, device
    )

    with registered_attention_layers(vllm_config, ["layer"]):
        builder = FlexAttentionMetadataBuilder(
            kv_cache_spec, ["layer"], vllm_config, device
        )

    metadata_no_hint = builder.build(
        common_prefix_len=0, common_attn_metadata=common_attn_metadata
    )
    metadata_no_hint.block_mask = metadata_no_hint._build_block_mask_direct()
    assert metadata_no_hint.block_mask.kv_num_blocks.max().item() > 1

    def diagonal_hint(q_block_idx, kv_block_idx, block_size):
        return q_block_idx == kv_block_idx

    metadata_with_hint = builder.build(
        common_prefix_len=0, common_attn_metadata=common_attn_metadata
    )
    metadata_with_hint.block_sparsity_hint = BlockSparsityHint(
        hint_fn=diagonal_hint,
    )
    metadata_with_hint.block_mask = metadata_with_hint._build_block_mask_direct()
    assert metadata_with_hint.block_mask.kv_num_blocks.max().item() <= 1


if __name__ == "__main__":
    pytest.main([__file__])
