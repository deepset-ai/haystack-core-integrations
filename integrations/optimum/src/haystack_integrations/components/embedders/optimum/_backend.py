# SPDX-FileCopyrightText: 2024-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

import numpy as np
import onnxruntime as ort
import torch
from haystack.utils import Secret, deserialize_secrets_inplace
from haystack.utils.hf import deserialize_hf_model_kwargs, serialize_hf_model_kwargs
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import RepositoryNotFoundError
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

from optimum.onnxruntime import (
    ORTModelForFeatureExtraction,
    ORTOptimizer,
    ORTQuantizer,
)

from .optimization import OptimumEmbedderOptimizationConfig
from .pooling import OptimumEmbedderPooling
from .quantization import OptimumEmbedderQuantizationConfig

# for sentence-transformers Pooling, we use the new module path if available. It also ships correct types
# we also keep compatibility with older versions of sentence-transformers
try:
    from sentence_transformers.sentence_transformer.modules import Pooling as SentenceTransformerPoolingLayer
except ImportError:
    from sentence_transformers.models import (  # type: ignore[import-not-found, no-redef]
        Pooling as SentenceTransformerPoolingLayer,
    )


# check_valid_model was removed from haystack.utils.hf in Haystack 3.0, so an embedding-only
# version of it is vendored here.
def check_valid_model(model_id: str, token: Secret | None) -> None:
    """
    Check if the provided model ID corresponds to a valid embedding model on HuggingFace Hub.

    :param model_id: A string representing the HuggingFace model ID.
    :param token: The optional authentication token.
    :raises ValueError: If the model is not found or is not an embedding model.
    """
    api = HfApi()
    try:
        model_info = api.model_info(model_id, token=token.resolve_value() if token else None)
    except RepositoryNotFoundError as e:
        msg = f"Model {model_id} not found on HuggingFace Hub. Please provide a valid HuggingFace model_id."
        raise ValueError(msg) from e

    if model_info.pipeline_tag not in ["sentence-similarity", "feature-extraction"]:
        msg = f"Model {model_id} is not an embedding model. Please provide an embedding model."
        raise ValueError(msg)


@dataclass
class _EmbedderParams:
    model: str
    token: Secret | None
    prefix: str
    suffix: str
    normalize_embeddings: bool
    onnx_execution_provider: str
    batch_size: int
    progress_bar: bool
    pooling_mode: str | OptimumEmbedderPooling | None
    model_kwargs: dict[str, Any] | None
    working_dir: str | None
    optimizer_settings: OptimumEmbedderOptimizationConfig | None
    quantizer_settings: OptimumEmbedderQuantizationConfig | None

    def serialize(self) -> dict[str, Any]:
        out = {}
        for field in self.__dataclass_fields__.keys():
            if field in [
                "pooling_mode",
                "token",
                "optimizer_settings",
                "quantizer_settings",
            ]:
                continue
            out[field] = copy.deepcopy(getattr(self, field))

        # Fixups.
        out["pooling_mode"] = str(self.pooling_mode) if self.pooling_mode is not None else None
        out["token"] = self.token.to_dict() if self.token else None
        out["optimizer_settings"] = self.optimizer_settings.to_dict() if self.optimizer_settings else None
        out["quantizer_settings"] = self.quantizer_settings.to_dict() if self.quantizer_settings else None

        out["model_kwargs"] = out["model_kwargs"] or {}
        out["model_kwargs"].pop("use_auth_token", None)
        out["model_kwargs"].pop("token", None)
        serialize_hf_model_kwargs(out["model_kwargs"])
        return out

    @classmethod
    def deserialize_inplace(cls, data: dict[str, Any]) -> dict[str, Any]:
        # Keys left out of the data (e.g. in hand-written YAML) keep their `__init__` defaults
        if data.get("pooling_mode") is not None:
            data["pooling_mode"] = OptimumEmbedderPooling.from_str(data["pooling_mode"])
        if data.get("optimizer_settings") is not None:
            data["optimizer_settings"] = OptimumEmbedderOptimizationConfig.from_dict(data["optimizer_settings"])
        if data.get("quantizer_settings") is not None:
            data["quantizer_settings"] = OptimumEmbedderQuantizationConfig.from_dict(data["quantizer_settings"])

        deserialize_secrets_inplace(data, keys=["token"])
        if data.get("model_kwargs") is not None:
            deserialize_hf_model_kwargs(data["model_kwargs"])
        return data


class _EmbedderBackend:
    def __init__(self, params: _EmbedderParams) -> None:
        check_valid_model(params.model, params.token)
        resolved_token = params.token.resolve_value() if params.token else None

        if isinstance(params.pooling_mode, str):
            params.pooling_mode = OptimumEmbedderPooling.from_str(params.pooling_mode)
        elif params.pooling_mode is None:
            params.pooling_mode = _pooling_from_model_config(params.model, resolved_token)

        if params.pooling_mode is None:
            modes = {e.value: e for e in OptimumEmbedderPooling}
            msg = (
                f"Pooling mode not found in model config and not specified by user."
                f" Supported modes are: {list(modes.keys())}"
            )
            raise ValueError(msg)

        params.model_kwargs = params.model_kwargs or {}

        if params.optimizer_settings or params.quantizer_settings:
            if not params.working_dir:
                msg = "Working directory is required for optimization and quantization"
                raise ValueError(msg)

        # Check if the model_kwargs contain the parameters, otherwise, populate them with values from init parameters
        params.model_kwargs.setdefault("model_id", params.model)
        params.model_kwargs.setdefault("provider", params.onnx_execution_provider)
        params.model_kwargs.setdefault("token", resolved_token)

        self.params = params
        self.model = None
        self.tokenizer = None
        self.pooling_layer: SentenceTransformerPoolingLayer | None = None

    def warm_up(self) -> None:
        if self.model is not None:
            return

        assert self.params.model_kwargs
        model_kwargs = copy.deepcopy(self.params.model_kwargs)

        # Build ONNX Runtime session options from a plain dict, e.g. `{"intra_op_num_threads": 1}`
        if isinstance(model_kwargs.get("session_options"), dict):
            session_options = ort.SessionOptions()
            for name, value in model_kwargs["session_options"].items():
                setattr(session_options, name, value)
            model_kwargs["session_options"] = session_options

        model = ORTModelForFeatureExtraction.from_pretrained(**model_kwargs, export=True)

        # Model ID will be passed explicitly if optimization/quantization is enabled.
        model_kwargs.pop("model_id", None)

        optimized_model = False
        if self.params.optimizer_settings:
            assert self.params.working_dir
            optimizer = ORTOptimizer.from_pretrained(model)
            save_dir = optimizer.optimize(
                save_dir=self.params.working_dir, optimization_config=self.params.optimizer_settings.to_optimum_config()
            )
            model = ORTModelForFeatureExtraction.from_pretrained(model_id=save_dir, **model_kwargs)
            optimized_model = True

        if self.params.quantizer_settings:
            assert self.params.working_dir

            # We need to create a subfolder for models that were optimized before quantization
            # since Optimum expects no more than one ONXX model in the working directory. There's
            # a file name parameter, but the optimizer only returns the working directory.
            working_dir = (
                Path(self.params.working_dir) if not optimized_model else Path(self.params.working_dir) / "quantized"
            )
            quantizer = ORTQuantizer.from_pretrained(model)
            save_dir = quantizer.quantize(
                save_dir=working_dir, quantization_config=self.params.quantizer_settings.to_optimum_config()
            )
            model = ORTModelForFeatureExtraction.from_pretrained(model_id=save_dir, **model_kwargs)

        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.params.model, token=self.params.token.resolve_value() if self.params.token else None
        )

        # We need the width of the embeddings to initialize the pooling layer
        # so we do a dummy forward pass with the model.
        width = self._tokenize_and_generate_outputs(["dummy input"])[1][0].size(
            dim=2
        )  # BaseModelOutput.last_hidden_state

        self.pooling_layer = SentenceTransformerPoolingLayer(
            width,
            pooling_mode_cls_token=self.params.pooling_mode == OptimumEmbedderPooling.CLS,
            pooling_mode_max_tokens=self.params.pooling_mode == OptimumEmbedderPooling.MAX,
            pooling_mode_mean_tokens=self.params.pooling_mode == OptimumEmbedderPooling.MEAN,
            pooling_mode_mean_sqrt_len_tokens=self.params.pooling_mode == OptimumEmbedderPooling.MEAN_SQRT_LEN,
            pooling_mode_weightedmean_tokens=self.params.pooling_mode == OptimumEmbedderPooling.WEIGHTED_MEAN,
            pooling_mode_lasttoken=self.params.pooling_mode == OptimumEmbedderPooling.LAST_TOKEN,
        )

    def _tokenize_and_generate_outputs(self, texts: list[str]) -> tuple[dict[str, Any], BaseModelOutput]:
        assert self.model is not None
        assert self.tokenizer is not None

        tokenizer_outputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(
            self.model.device
        )
        model_inputs = {k: v for k, v in tokenizer_outputs.items() if k in self.model.input_names}
        model_outputs = self.model(**model_inputs)
        return tokenizer_outputs, model_outputs

    @property
    def parameters(self) -> _EmbedderParams:
        return self.params

    def pool_embeddings(self, model_output: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        assert self.pooling_layer is not None
        features = {"token_embeddings": model_output, "attention_mask": attention_mask}
        pooled_outputs = self.pooling_layer.forward(features)
        return pooled_outputs["sentence_embedding"]

    @overload
    def embed_texts(self, texts_to_embed: str) -> list[float]: ...

    @overload
    def embed_texts(self, texts_to_embed: list[str]) -> list[list[float]]: ...

    def embed_texts(
        self,
        texts_to_embed: str | list[str],
    ) -> list[list[float]] | list[float]:
        assert self.model is not None
        assert self.tokenizer is not None

        if isinstance(texts_to_embed, str):
            texts = [texts_to_embed]
        else:
            texts = texts_to_embed

        device = self.model.device

        # Sorting by length
        length_sorted_idx = np.argsort([-len(sen) for sen in texts])
        sentences_sorted = [texts[idx] for idx in length_sorted_idx]

        all_embeddings = []
        for i in tqdm(
            range(0, len(sentences_sorted), self.params.batch_size),
            disable=not self.params.progress_bar,
            desc="Calculating embeddings",
        ):
            batch = sentences_sorted[i : i + self.params.batch_size]
            tokenizer_output, model_output = self._tokenize_and_generate_outputs(batch)
            sentence_embeddings = self.pool_embeddings(model_output[0], tokenizer_output["attention_mask"].to(device))
            all_embeddings.append(sentence_embeddings)

        embeddings = torch.cat(all_embeddings, dim=0)

        if self.params.normalize_embeddings:
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

        embeddings = embeddings.tolist()

        # Reorder embeddings according to original order
        reordered_embeddings: list[list[float]] = [None] * len(texts)  # type: ignore
        for embedding, idx in zip(embeddings, length_sorted_idx, strict=True):
            reordered_embeddings[idx] = embedding

        if isinstance(texts_to_embed, str):
            return reordered_embeddings[0]
        else:
            return reordered_embeddings


def _pooling_from_model_config(model: str, token: str | None = None) -> OptimumEmbedderPooling | None:
    try:
        pooling_config_path = hf_hub_download(repo_id=model, token=token, filename="1_Pooling/config.json")
    except Exception as e:
        msg = f"An error occurred while downloading the model config: {e}"
        raise ValueError(msg) from e

    with open(pooling_config_path) as f:
        pooling_config = json.load(f)

    if "pooling_mode" in pooling_config:
        # Newer versions of Sentence Transformers save one mode by name, or a list of modes
        modes = pooling_config["pooling_mode"]
        if isinstance(modes, str):
            modes = [modes]
        modes_map = _POOLING_MODES_MAP
    else:
        # Older versions save a boolean for each mode, e.g. `"pooling_mode_mean_tokens": true`
        modes = [key for key, value in pooling_config.items() if key.startswith("pooling_mode") and value]
        modes_map = _LEGACY_POOLING_MODES_MAP

    # If exactly one pooling mode is found, return it. Combinations of pooling modes are not supported.
    return modes_map.get(modes[0]) if len(modes) == 1 else None


_POOLING_MODES_MAP = {
    "cls": OptimumEmbedderPooling.CLS,
    "mean": OptimumEmbedderPooling.MEAN,
    "max": OptimumEmbedderPooling.MAX,
    "mean_sqrt_len_tokens": OptimumEmbedderPooling.MEAN_SQRT_LEN,
    "weightedmean": OptimumEmbedderPooling.WEIGHTED_MEAN,
    "lasttoken": OptimumEmbedderPooling.LAST_TOKEN,
}

_LEGACY_POOLING_MODES_MAP = {
    "pooling_mode_cls_token": OptimumEmbedderPooling.CLS,
    "pooling_mode_mean_tokens": OptimumEmbedderPooling.MEAN,
    "pooling_mode_max_tokens": OptimumEmbedderPooling.MAX,
    "pooling_mode_mean_sqrt_len_tokens": OptimumEmbedderPooling.MEAN_SQRT_LEN,
    "pooling_mode_weightedmean_tokens": OptimumEmbedderPooling.WEIGHTED_MEAN,
    "pooling_mode_lasttoken": OptimumEmbedderPooling.LAST_TOKEN,
}
