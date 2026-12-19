# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import CLIPModel

from ....conftest import IMAGE_ASSETS, HfRunner, PromptImageInput, VllmRunner
from ...utils import check_embeddings_close

HF_TEXT_PROMPTS = [
    "a photo of a stop sign",
    "a photo of a cherry blossom",
]

HF_IMAGE_PROMPTS = IMAGE_ASSETS.prompts(
    {
        "stop_sign": "",
        "cherry_blossom": "",
    }
)

MODELS = ["openai/clip-vit-base-patch32"]


def _encoder_stats(worker):
    manager = worker.model_runner.model_state.encoder_runner.cudagraph_manager
    assert manager is not None and manager.is_captured()
    return manager.get_cumulative_stats()


@pytest.mark.core_model
def test_clip_encoder_cudagraph(vllm_runner, image_assets, monkeypatch):
    """Keep image order and text features across graph replay and eager fallback."""
    # Submit the entire batch before scheduling so three images exceed the budget.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    a, b = (asset.pil_image for asset in image_assets)
    text = HF_TEXT_PROMPTS[0]
    with vllm_runner(
        MODELS[0],
        runner="pooling",
        max_model_len=77,
        max_num_seqs=4,
        mm_processor_cache_gb=0,
        enable_prefix_caching=False,
        compilation_config={
            "cudagraph_mode": "NONE",
            "cudagraph_mm_encoder": True,
            # Two images, each with 49 patches and a class token.
            "encoder_cudagraph_max_token_budget": 100,
        },
    ) as model:
        (before,) = model.collective_rpc(_encoder_stats)
        text_only = model.embed([text])[0]
        mixed = model.embed(["", text, ""], images=[b, None, a])
        single = model.embed([""], images=[a])[0]
        fallback = model.embed([""] * 3, images=[a, b, b.rotate(90)])
        (after,) = model.collective_rpc(_encoder_stats)
        assert after["graph_hits"] - before["graph_hits"] == 3
        assert after["graph_misses"] - before["graph_misses"] == 3
        check_embeddings_close(
            embeddings_0_lst=[fallback[1], text_only, fallback[0], fallback[0]],
            embeddings_1_lst=[*mixed, single],
            name_0="eager",
            name_1="replay",
        )


def _run_test(
    hf_runner: type[HfRunner],
    vllm_runner: type[VllmRunner],
    input_cases: list[tuple[list[str], PromptImageInput]],
    model: str,
    *,
    dtype: str,
    mm_device_do_normalize: bool,
) -> None:
    # NOTE: take care of the order. run vLLM first, and then run HF.
    # vLLM needs a fresh new process without cuda initialization.
    # if we run HF first, the cuda initialization will be done and it
    # will hurt multiprocessing backend with fork method (the default method).
    with vllm_runner(
        model,
        runner="pooling",
        dtype=dtype,
        enforce_eager=True,
        max_model_len=77,
        mm_device_do_normalize=mm_device_do_normalize,
    ) as vllm_model:
        mm_config = vllm_model.llm.llm_engine.model_config.multimodal_config
        assert mm_config.mm_device_do_normalize == mm_device_do_normalize

        vllm_outputs_per_case = [
            vllm_model.embed(input_texts, images=input_images)
            for input_texts, input_images in input_cases
        ]

        texts = [HF_TEXT_PROMPTS[0]]
        images = [input_cases[1][1][0]]
        with pytest.raises(ValueError, match="not both"):
            vllm_model.embed(texts, images=images)

        # Should still be able to run subsequent requests
        vllm_model.embed(texts)
        vllm_model.embed([""], images=images)

        # Mixed image+text batch must not skip the text encoder (#53091).
        mixed_outputs = vllm_outputs_per_case[2]
        check_embeddings_close(
            embeddings_0_lst=[vllm_outputs_per_case[0][0]],
            embeddings_1_lst=[mixed_outputs[0]],
            name_0="text_only",
            name_1="mixed_text",
        )
        check_embeddings_close(
            embeddings_0_lst=[vllm_outputs_per_case[1][0]],
            embeddings_1_lst=[mixed_outputs[1]],
            name_0="image_only",
            name_1="mixed_image",
        )
        empty_text = vllm_model.embed([""])
        empty_sim = torch.nn.functional.cosine_similarity(
            torch.tensor(mixed_outputs[0]),
            torch.tensor(empty_text[0]),
            dim=0,
        )
        assert empty_sim < 0.99, (
            "Mixed-batch text embedding collapsed to the empty-string vector "
            f"(cosine={empty_sim:.4f})"
        )

    with hf_runner(model, dtype=dtype, auto_cls=CLIPModel) as hf_model:
        hf_outputs_per_case = []
        for input_texts, input_images in input_cases:
            all_inputs = hf_model.get_inputs(input_texts, images=input_images)

            hf_outputs = []
            for inputs in all_inputs:
                inputs = hf_model.wrap_device(inputs)

                if "pixel_values" in inputs:
                    pooled_output = hf_model.model.get_image_features(
                        pixel_values=inputs.pixel_values,
                    )
                else:
                    pooled_output = hf_model.model.get_text_features(
                        input_ids=inputs.input_ids,
                        attention_mask=inputs.attention_mask,
                    )

                if not isinstance(pooled_output, torch.Tensor):
                    pooled_output = pooled_output.pooler_output
                pooled_output = pooled_output.squeeze(0)
                hf_outputs.append(pooled_output.tolist())

            hf_outputs_per_case.append(hf_outputs)

    for hf_outputs, vllm_outputs in zip(hf_outputs_per_case, vllm_outputs_per_case):
        check_embeddings_close(
            embeddings_0_lst=hf_outputs,
            embeddings_1_lst=vllm_outputs,
            name_0="hf",
            name_1="vllm",
        )


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("dtype", ["float"])
@pytest.mark.parametrize("mm_device_do_normalize", [True, False])
def test_models(
    hf_runner,
    vllm_runner,
    image_assets,
    model: str,
    dtype: str,
    mm_device_do_normalize: bool,
) -> None:
    text_images = [None] * len(HF_TEXT_PROMPTS)
    images = [asset.pil_image for asset in image_assets]
    input_cases = [
        (HF_TEXT_PROMPTS, text_images),
        (HF_IMAGE_PROMPTS, images),
        ([HF_TEXT_PROMPTS[0], HF_IMAGE_PROMPTS[0]], [None, images[0]]),
    ]

    _run_test(
        hf_runner,
        vllm_runner,
        input_cases,
        model,
        dtype=dtype,
        mm_device_do_normalize=mm_device_do_normalize,
    )
