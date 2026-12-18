# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from typing import Any

from botocore.config import Config
from botocore.exceptions import ClientError
from haystack import Document, component, default_from_dict, default_to_dict, logging
from haystack.components.converters.image.image_utils import (
    _batch_convert_pdf_pages_to_images,
    _encode_image_to_base64,
    _extract_image_sources_info,
    _PDFPageInfo,
)
from haystack.dataclasses import ByteStream
from haystack.utils.auth import Secret
from tqdm import tqdm

from haystack_integrations.common.amazon_bedrock.errors import (
    AmazonBedrockConfigurationError,
    AmazonBedrockInferenceError,
)
from haystack_integrations.common.amazon_bedrock.utils import get_aws_session
from haystack_integrations.components.embedders.amazon_bedrock.utils import (
    EmbeddingModelFamily,
    _resolve_model_family,
)

logger = logging.getLogger(__name__)


@component
class AmazonBedrockDocumentImageEmbedder:
    """
    A component for computing Document embeddings based on images using Amazon Bedrock models.

    The embedding of each Document is stored in the `embedding` field of the Document.

    ### Usage example
    ```python
    from haystack import Document
    rom haystack_integrations.components.embedders.amazon_bedrock import AmazonBedrockDocumentImageEmbedder

    os.environ["AWS_ACCESS_KEY_ID"] = "..."
    os.environ["AWS_SECRET_ACCESS_KEY_ID"] = "..."
    os.environ["AWS_DEFAULT_REGION"] = "..."

    embedder = AmazonBedrockDocumentImageEmbedder(model="amazon.titan-embed-image-v1")

    documents = [
        Document(content="A photo of a cat", meta={"file_path": "cat.jpg"}),
        Document(content="A photo of a dog", meta={"file_path": "dog.jpg"}),
    ]

    result = embedder.run(documents=documents)
    documents_with_embeddings = result["documents"]
    print(documents_with_embeddings)

    # [Document(id=...,
    #           content='A photo of a cat',
    #           meta={'file_path': 'cat.jpg',
    #                 'embedding_source': {'type': 'image', 'file_path_meta_field': 'file_path'}},
    #           embedding=vector of size 512),
    #  ...]
    ```
    """

    def __init__(
        self,
        *,
        model: str,
        aws_access_key_id: Secret | None = Secret.from_env_var("AWS_ACCESS_KEY_ID", strict=False),  # noqa: B008
        aws_secret_access_key: Secret | None = Secret.from_env_var(  # noqa: B008
            "AWS_SECRET_ACCESS_KEY", strict=False
        ),
        aws_session_token: Secret | None = Secret.from_env_var("AWS_SESSION_TOKEN", strict=False),  # noqa: B008
        aws_region_name: Secret | str | None = Secret.from_env_var("AWS_DEFAULT_REGION", strict=False),  # noqa: B008
        aws_profile_name: Secret | None = Secret.from_env_var("AWS_PROFILE", strict=False),  # noqa: B008
        file_path_meta_field: str = "file_path",
        root_path: str | None = None,
        image_size: tuple[int, int] | None = None,
        progress_bar: bool = True,
        include_content: bool = False,
        meta_fields_to_embed: list[str] | None = None,
        embedding_separator: str = "\n",
        boto3_config: dict[str, Any] | None = None,
        model_family: EmbeddingModelFamily | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Creates a AmazonBedrockDocumentImageEmbedder component.

        :param model: The embedding model to use.
            Amazon Titan and Cohere multimodal embedding models are supported, for example:
            "amazon.titan-embed-image-v1", "cohere.embed-english-v3", "cohere.embed-multilingual-v3",
            "cohere.embed-v4:0".
            To find all supported models, refer to the Amazon Bedrock
            [documentation](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html) and
            filter for "embedding", then select multimodal models from the Amazon Titan and Cohere series.
            Inference profile IDs and ARNs are accepted too. If the ID doesn't name the model, set `model_family`.
        :param aws_access_key_id: AWS access key ID.
        :param aws_secret_access_key: AWS secret access key.
        :param aws_session_token: AWS session token.
        :param aws_region_name: AWS region name.
        :param aws_profile_name: AWS profile name.
        :param file_path_meta_field: The metadata field in the Document that contains the file path to the image or PDF.
        :param root_path: The root directory path where document files are located. If provided, file paths in
            document metadata will be resolved relative to this path. If None, file paths are treated as absolute paths.
        :param image_size:
            If provided, resizes the image to fit within the specified dimensions (width, height) while
            maintaining aspect ratio. This reduces file size, memory usage, and processing time, which is beneficial
            when working with models that have resolution constraints or when transmitting images to remote services.
        :param progress_bar:
            If `True`, shows a progress bar when embedding documents.
        :param include_content: Whether to embed `Document.content` together with the image. Currently supported only
            for Cohere Embed v4. If `model` doesn't name the model and `model_family` is `"cohere"`, the model can't be
            checked, so set it only if the inference profile uses Cohere Embed v4.
        :param meta_fields_to_embed: Metadata fields to include with `Document.content` when `include_content=True`.
        :param embedding_separator: Separator used to concatenate metadata values and `Document.content`.
        :param boto3_config: Dictionary of configuration options for the underlying Boto3 client.
            Can be used to tune [retry behavior](https://docs.aws.amazon.com/boto3/latest/guide/retries.html)
            and other low-level settings like timeouts and connection management.
        :param model_family: The model family that determines the request and response format, `"cohere"` or
            `"titan"`. Set it when `model` doesn't name the model, for example for an
            [application inference profile](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles.html)
            ARN. If not set, the family is detected from `model`.
        :param kwargs: Additional parameters to pass for model inference.
            For example, `embeddingConfig` for Amazon Titan models, and `embedding_types` and
            `output_dimension` (Cohere Embed v4 only) for Cohere models.
        :raises ValueError: If the model is not supported, `model_family` is invalid, `include_content` is set for a
            model other than Cohere Embed v4, or multiple `embedding_types` are provided.
        :raises AmazonBedrockConfigurationError: If the AWS environment is not configured correctly.
        """
        self._resolved_model_family = _resolve_model_family(model, model_family)

        self.file_path_meta_field = file_path_meta_field
        self.root_path = root_path or ""
        self.model = model
        self.model_family = model_family
        self.boto3_config = boto3_config

        self.aws_access_key_id = aws_access_key_id
        self.aws_secret_access_key = aws_secret_access_key
        self.aws_session_token = aws_session_token
        self.aws_region_name = aws_region_name
        self.aws_profile_name = aws_profile_name
        self.image_size = image_size
        self.progress_bar = progress_bar
        # An ID that doesn't name a Cohere embedding model, such as an application inference profile ARN, can't be
        # checked, so `include_content` is rejected only for Titan and for IDs that name another Cohere model.
        if include_content and (
            self._resolved_model_family != "cohere" or ("cohere.embed" in model and "cohere.embed-v4" not in model)
        ):
            msg = "include_content=True is currently supported only for Cohere Embed v4."
            raise ValueError(msg)
        self.include_content = include_content
        self.meta_fields_to_embed = meta_fields_to_embed or []
        self.embedding_separator = embedding_separator
        self.kwargs = kwargs
        self.embedding_types = None

        if embedding_types := self.kwargs.get("embedding_types"):
            if len(embedding_types) > 1:
                msg = (
                    "You have provided multiple embedding_types for Cohere model. "
                    "AmazonBedrockDocumentImageEmbedder only supports one embedding_type at a time."
                )
                raise ValueError(msg)
            self.embedding_types = embedding_types

        self._client: Any = None

    def warm_up(self) -> None:
        """Create the Amazon Bedrock client."""
        if self._client is not None:
            return

        def resolve_secret(secret: Secret | str | None) -> str | None:
            return secret.resolve_value() if isinstance(secret, Secret) else secret

        try:
            session = get_aws_session(
                aws_access_key_id=resolve_secret(self.aws_access_key_id),
                aws_secret_access_key=resolve_secret(self.aws_secret_access_key),
                aws_session_token=resolve_secret(self.aws_session_token),
                aws_region_name=resolve_secret(self.aws_region_name),
                aws_profile_name=resolve_secret(self.aws_profile_name),
            )
            config = Config(
                user_agent_extra="x-client-framework:haystack", **(self.boto3_config if self.boto3_config else {})
            )
            self._client = session.client("bedrock-runtime", config=config)
        except Exception as exception:
            msg = (
                "Could not connect to Amazon Bedrock. Make sure the AWS environment is configured correctly. "
                "See https://boto3.amazonaws.com/v1/documentation/api/latest/guide/quickstart.html#configuration"
            )
            raise AmazonBedrockConfigurationError(msg) from exception

    def close(self) -> None:
        """Close the Amazon Bedrock client."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        serialization_dict = default_to_dict(
            self,
            file_path_meta_field=self.file_path_meta_field,
            root_path=self.root_path,
            model=self.model,
            aws_access_key_id=self.aws_access_key_id,
            aws_secret_access_key=self.aws_secret_access_key,
            aws_session_token=self.aws_session_token,
            aws_region_name=self.aws_region_name,
            aws_profile_name=self.aws_profile_name,
            progress_bar=self.progress_bar,
            boto3_config=self.boto3_config,
            image_size=self.image_size,
            model_family=self.model_family,
            include_content=self.include_content,
            meta_fields_to_embed=self.meta_fields_to_embed,
            embedding_separator=self.embedding_separator,
            **self.kwargs,
        )
        return serialization_dict

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AmazonBedrockDocumentImageEmbedder":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary to deserialize from.
        :returns:
            Deserialized component.
        """
        return default_from_dict(cls, data)

    @component.output_types(documents=list[Document])
    def run(self, documents: list[Document]) -> dict[str, list[Document]]:
        """
        Embed a list of images.

        :param documents:
            Documents to embed.

        :returns:
            A dictionary with the following keys:
            - `documents`: Documents with embeddings.
        """
        self.warm_up()
        if not isinstance(documents, list) or (documents and not isinstance(documents[0], Document)):
            msg = (
                "AmazonBedrockDocumentImageEmbedder expects a list of Documents as input. "
                "In case you want to embed a string, please use the AmazonBedrockTextEmbedder."
            )
            raise TypeError(msg)
        images_source_info = _extract_image_sources_info(
            documents=documents, file_path_meta_field=self.file_path_meta_field, root_path=self.root_path
        )

        images_to_embed: list = [None] * len(documents)
        pdf_page_infos: list[_PDFPageInfo] = []

        for doc_idx, image_source_info in enumerate(images_source_info):
            if image_source_info["mime_type"] == "application/pdf":
                # Store PDF documents for later processing
                page_number = image_source_info.get("page_number")

                pdf_page_info: _PDFPageInfo = {
                    "doc_idx": doc_idx,
                    "path": image_source_info["path"],
                    # page_number is added but mypy doesn't know that
                    "page_number": page_number,  # type: ignore[typeddict-item]
                }
                pdf_page_infos.append(pdf_page_info)
            else:
                # Process images directly
                image_byte_stream = ByteStream.from_file_path(
                    filepath=image_source_info["path"], mime_type=image_source_info["mime_type"]
                )
                mime_type, base64_image = _encode_image_to_base64(bytestream=image_byte_stream, size=self.image_size)
                if self._resolved_model_family == "cohere":
                    images_to_embed[doc_idx] = f"data:{mime_type};base64,{base64_image}"
                else:
                    images_to_embed[doc_idx] = base64_image

        pdf_images_by_doc_idx = _batch_convert_pdf_pages_to_images(
            pdf_page_infos=pdf_page_infos, return_base64=True, size=self.image_size
        )

        # the pdf_images_by_doc_idx has base64 images but mypy cant detect that
        for doc_idx, base64_image in pdf_images_by_doc_idx.items():  # type: ignore[assignment]
            pdf_image_uri = (
                f"data:image/jpeg;base64,{base64_image}" if self._resolved_model_family == "cohere" else base64_image
            )
            images_to_embed[doc_idx] = pdf_image_uri

        none_images_doc_ids = [documents[doc_idx].id for doc_idx, image in enumerate(images_to_embed) if image is None]
        if none_images_doc_ids:
            msg = f"Conversion failed for some documents. Document IDs: {none_images_doc_ids}."
            raise RuntimeError(msg)

        if self._resolved_model_family == "cohere":
            embeddings = self._embed_cohere(image_uris=images_to_embed, documents=documents)
        else:
            embeddings = self._embed_titan(images=images_to_embed)

        docs_with_embeddings = []

        for doc, emb in zip(documents, embeddings, strict=True):
            # we store this information for later inspection
            new_meta = {
                **doc.meta,
                "embedding_source": {"type": "image", "file_path_meta_field": self.file_path_meta_field},
            }
            new_doc = replace(doc, meta=new_meta, embedding=emb)
            docs_with_embeddings.append(new_doc)

        return {"documents": docs_with_embeddings}

    def _embed_titan(self, images: list[str]) -> list[list[float]]:
        """
        Internal method to embed base64 images using Amazon Titan models.

        :param images: List of base64 images.
        :return: List of embeddings.
        """

        titan_body = {}
        if embedding_config := self.kwargs.get("embeddingConfig"):
            titan_body["embeddingConfig"] = embedding_config  # optional parameter for Amazon Titan models

        all_embeddings = []

        for image in tqdm(images, disable=not self.progress_bar, desc="Creating embeddings"):
            body = {"inputImage": image, **titan_body}
            try:
                response = self._client.invoke_model(
                    body=json.dumps(body), modelId=self.model, accept="*/*", contentType="application/json"
                )
            except ClientError as exception:
                msg = f"Could not perform inference for Amazon Bedrock model {self.model} due to:\n{exception}"
                raise AmazonBedrockInferenceError(msg) from exception

            response_body = json.loads(response.get("body").read())
            embedding = response_body["embedding"]
            all_embeddings.append(embedding)

        return all_embeddings

    def _embed_cohere(self, image_uris: list[str], documents: list[Document]) -> list[list[float]]:
        """
        Internal method to embed base64 images using Cohere models.

        :param image_uris: List of image uris containing the base64 image and the mime type.
        :param documents: Documents paired with images. Their text is included when `include_content=True`.
        :return: List of embeddings.
        """

        cohere_body: dict[str, Any] = {"input_type": "search_document" if self.include_content else "image"}
        if self.embedding_types:
            cohere_body["embedding_types"] = self.embedding_types
        if (output_dimension := self.kwargs.get("output_dimension")) is not None:
            cohere_body["output_dimension"] = output_dimension  # optional parameter for Cohere Embed v4

        all_embeddings = []

        for image, doc in tqdm(
            zip(image_uris, documents, strict=True),
            total=len(image_uris),
            disable=not self.progress_bar,
            desc="Creating embeddings",
        ):
            if self.include_content:
                meta_values = [str(doc.meta[key]) for key in self.meta_fields_to_embed if doc.meta.get(key) is not None]
                text = self.embedding_separator.join([*meta_values, doc.content or ""])
                body = {
                    "inputs": [
                        {
                            "content": [
                                {"type": "text", "text": text},
                                {"type": "image_url", "image_url": {"url": image}},
                            ]
                        }
                    ],
                    **cohere_body,
                }
            else:
                body = {"images": [image], **cohere_body}
            try:
                response = self._client.invoke_model(
                    body=json.dumps(body), modelId=self.model, accept="*/*", contentType="application/json"
                )
            except ClientError as exception:
                msg = f"Could not perform inference for Amazon Bedrock model {self.model} due to:\n{exception}"
                raise AmazonBedrockInferenceError(msg) from exception

            response_body = json.loads(response.get("body").read())
            cohere_embeddings = response_body["embeddings"]

            # depending on the model and embedding_types, Cohere returns a dict with the embedding types as keys
            # or a list of lists
            embeddings_list = (
                next(iter(cohere_embeddings.values())) if isinstance(cohere_embeddings, dict) else cohere_embeddings
            )
            all_embeddings.extend(embeddings_list)

        return all_embeddings
