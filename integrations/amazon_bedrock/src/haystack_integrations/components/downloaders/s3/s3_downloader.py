# SPDX-FileCopyrightText: 2023-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import os
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from botocore.config import Config
from haystack import component, default_from_dict, default_to_dict, logging
from haystack.dataclasses import Document
from haystack.utils.auth import Secret
from haystack.utils.callable_serialization import deserialize_callable, serialize_callable

from haystack_integrations.common.amazon_bedrock.utils import get_aws_session
from haystack_integrations.common.s3.utils import S3Storage

logger = logging.getLogger(__name__)


@component
class S3Downloader:
    """
    A component for downloading files from AWS S3 Buckets to local filesystem.

    Supports filtering by file extensions.
    """

    def __init__(
        self,
        *,
        aws_access_key_id: Secret | None = Secret.from_env_var("AWS_ACCESS_KEY_ID", strict=False),  # noqa: B008
        aws_secret_access_key: Secret | None = Secret.from_env_var(  # noqa: B008
            "AWS_SECRET_ACCESS_KEY", strict=False
        ),
        aws_session_token: Secret | None = Secret.from_env_var("AWS_SESSION_TOKEN", strict=False),  # noqa: B008
        aws_region_name: Secret | str | None = Secret.from_env_var("AWS_DEFAULT_REGION", strict=False),  # noqa: B008
        aws_profile_name: Secret | None = Secret.from_env_var("AWS_PROFILE", strict=False),  # noqa: B008
        boto3_config: dict[str, Any] | None = None,
        file_root_path: str | None = None,
        file_extensions: list[str] | None = None,
        file_name_meta_key: str = "file_name",
        max_workers: int = 32,
        max_cache_size: int = 100,
        s3_key_generation_function: Callable[[Document], str] | None = None,
        s3_bucket_name_env: str = "S3_DOWNLOADER_BUCKET",
    ) -> None:
        """
        Initializes the `S3Downloader` with the provided parameters.

        Note that the AWS credentials are not required if the AWS environment is configured correctly. These are loaded
        automatically from the environment or the AWS configuration file and do not need to be provided explicitly via
        the constructor. If the AWS environment is not configured users need to provide the AWS credentials via the
        constructor. Three required parameters are `aws_access_key_id`, `aws_secret_access_key`,
        and `aws_region_name`.

        :param aws_access_key_id: AWS access key ID.
        :param aws_secret_access_key: AWS secret access key.
        :param aws_session_token: AWS session token.
        :param aws_region_name: AWS region name.
        :param aws_profile_name: AWS profile name.
        :param boto3_config: Dictionary of configuration options for the underlying Boto3 client.
            Can be used to tune [retry behavior](https://docs.aws.amazon.com/boto3/latest/guide/retries.html)
            and other low-level settings like timeouts and connection management.
        :param file_root_path: The path where the file will be downloaded.
            Can be set through this parameter or the `FILE_ROOT_PATH` environment variable.
            If none of them is set, a `ValueError` is raised.
            Downloads are confined to this directory: a document whose file name resolves outside of it
            (for example an absolute path or one containing `..`) is logged and skipped instead of written.
        :param file_extensions: The file extensions that are permitted to be downloaded.
            By default, all file extensions are allowed.
        :param max_workers: The maximum number of workers to use for concurrent downloads.
        :param max_cache_size: The maximum number of files to cache.
        :param file_name_meta_key: The name of the meta key that contains the file name to download. The file name
            will also be used to create local file path for download, relative to `file_root_path`.
            By default, the `Document.meta["file_name"]` is used. If you want to use a
            different key in `Document.meta`, you can set it here.
        :param s3_key_generation_function: An optional function that generates the S3 key for the file to download.
            If not provided, the default behavior is to use `Document.meta[file_name_meta_key]`.
            The function must accept a `Document` object and return a string.
            If the environment variable `S3_DOWNLOADER_PREFIX` is set, its value will be automatically
            prefixed to the generated S3 key.
        :param s3_bucket_name_env: The name of the environment variable of the S3 bucket to download files from.
            By default, the value is `"S3_DOWNLOADER_BUCKET"`.
        :raises ValueError: If the `file_root_path` is not set through
            the constructor or the `FILE_ROOT_PATH` environment variable.
        :raises AWSConfigurationError: If the provided AWS credentials are invalid.

        """

        # Set up download directory
        file_root_path = file_root_path or os.getenv("FILE_ROOT_PATH")

        if file_root_path is None:
            msg = (
                "The path where files will be downloaded is not set. Please set the "
                "`file_root_path` init parameter or the `FILE_ROOT_PATH` environment variable."
            )
            raise ValueError(msg)

        self.file_root_path = Path(file_root_path)

        self.aws_access_key_id = aws_access_key_id
        self.aws_secret_access_key = aws_secret_access_key
        self.aws_region_name = aws_region_name
        self.aws_session_token = aws_session_token
        self.aws_profile_name = aws_profile_name
        self.boto3_config = boto3_config
        self.file_extensions = [e.lower() for e in file_extensions] if file_extensions else None
        self.max_workers = max_workers
        self.max_cache_size = max_cache_size
        self.file_name_meta_key = file_name_meta_key
        self.s3_key_generation_function = s3_key_generation_function
        self.s3_bucket_name_env = s3_bucket_name_env

        self._storage: S3Storage | None = None

    def warm_up(self) -> None:
        """
        Warm up the component by initializing the settings and storage.

        :raises ValueError: If the environment variable naming the S3 bucket (`s3_bucket_name_env`, by default
            `S3_DOWNLOADER_BUCKET`) is not set.
        :raises S3ConfigurationError: If the S3 client cannot be created.
        """
        if self._storage is not None:
            return

        def resolve_secret(secret: Secret | str | None) -> str | None:
            return secret.resolve_value() if isinstance(secret, Secret) else secret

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
        self.file_root_path.mkdir(parents=True, exist_ok=True)
        self._storage = S3Storage.from_env(session=session, config=config, s3_bucket_name_env=self.s3_bucket_name_env)

    def close(self) -> None:
        """Close the owned S3 client."""
        if self._storage is not None:
            self._storage.close()
            self._storage = None

    @component.output_types(documents=list[Document])
    def run(
        self,
        documents: list[Document],
    ) -> dict[str, list[Document]]:
        """
        Download files from AWS S3 Buckets to local filesystem.

        Return enriched `Document`s with the path of the downloaded file.
        :param documents: Document containing the name of the file to download in the meta field.
        :returns: A dictionary with:
            - `documents`: The downloaded `Document`s; each has `meta['file_path']`. Documents whose file name
              is missing, or resolves outside of `file_root_path`, are logged and skipped.
        :raises S3Error: If a download attempt fails or the file does not exist in the S3 bucket.
        """

        self.warm_up()

        filtered_documents = self._filter_documents_by_extensions(documents) if self.file_extensions else documents

        if not filtered_documents:
            return {"documents": []}

        try:
            max_workers = min(self.max_workers, len(filtered_documents) if filtered_documents else self.max_workers)
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                iterable = executor.map(self._download_file, filtered_documents)
        finally:
            self._cleanup_cache(filtered_documents)

        downloaded_documents = [d for d in iterable if d is not None]
        return {"documents": downloaded_documents}

    def _filter_documents_by_extensions(self, documents: list[Document]) -> list[Document]:
        """Filter documents by file extensions."""
        if not self.file_extensions:
            return documents
        return [
            doc
            for doc in documents
            if Path(doc.meta.get(self.file_name_meta_key, "")).suffix.lower() in self.file_extensions
        ]

    def _resolve_local_file_path(self, file_name: str) -> Path:
        """
        Resolve the local download path for a file name and ensure it stays inside `file_root_path`.

        The file name comes from document metadata, which may be influenced by untrusted input. Without this
        check an absolute file name or one containing `..` segments would escape the download directory, and
        the S3 object would be written anywhere the process can write.

        :param file_name: The file name taken from the document metadata.
        :returns: The resolved local path, guaranteed to be inside the resolved `file_root_path`.
        :raises ValueError: If the resolved path is outside `file_root_path` or is the root directory itself.
        """
        root = self.file_root_path.resolve()
        candidate = (root / file_name).resolve()

        if not candidate.is_relative_to(root):
            msg = (
                f"Refusing to download to a path outside of 'file_root_path': {file_name!r}. "
                f"Resolved path: '{candidate}', configured root: '{root}'."
            )
            raise ValueError(msg)
        if candidate == root:
            msg = f"Refusing to overwrite the download root directory with the file {file_name!r}."
            raise ValueError(msg)

        return candidate

    def _download_file(self, document: Document) -> Document | None:
        """
        Download a single file from AWS S3 Bucket to local filesystem.

        :param document: `Document` with the name of the file to download in the meta field.
        :returns:
            The same `Document` with `meta` containing the `file_path` of the downloaded file, or `None` if the
            document has no file name in its metadata or its file name resolves outside of `file_root_path`.
            Both cases are logged and skipped rather than raised.
        :raises S3Error: If the download or head request fails or the file does not exist in the S3 bucket.
        """

        file_name = document.meta.get(self.file_name_meta_key)
        if not file_name:
            logger.warning(
                f"Document missing required file name metadata key '{self.file_name_meta_key}'. Skipping download."
            )
            return None

        try:
            file_path = self._resolve_local_file_path(str(file_name))
        except ValueError as error:
            logger.warning("Skipping download of {file_name}: {error}", file_name=repr(file_name), error=str(error))
            return None

        # if the file exists, avoid downloading it and just update the timestamp
        try:
            os.utime(file_path, None)
        except FileNotFoundError:
            s3_key = self.s3_key_generation_function(document) if self.s3_key_generation_function else file_name
            # download to a temp path to prevent other downloaders running concurrently to see a partially-written file
            tmp_path = file_path.with_name(f"{file_path.name}.tmp-{uuid.uuid4().hex}")
            try:
                # S3 keys often contain folders (e.g. "reports/2026/a.pdf"), which boto3 does not create locally
                file_path.parent.mkdir(parents=True, exist_ok=True)
                # we know that _storage is not None after warm_up() is called, but mypy does not know that
                self._storage.download(key=s3_key, local_file_path=tmp_path)  # type: ignore[union-attr]
                os.replace(tmp_path, file_path)
            finally:
                tmp_path.unlink(missing_ok=True)

        document.meta["file_path"] = str(file_path)
        return document

    def _cleanup_cache(self, documents: list[Document]) -> None:
        """
        Remove least-recently-accessed cache files when cache exceeds `max_cache_size`.

        :param documents: List of Document objects being used containing `cache_id` metadata.
        """
        requested_ids = {
            str(abs(hash(str(doc.meta.get("cache_id", ""))))) for doc in documents if doc.meta.get("cache_id")
        }

        # nested file names are cached in subfolders
        all_files = [p for p in self.file_root_path.rglob("*") if p.is_file()]
        misses = [p for p in all_files if p.stem not in requested_ids]

        overflow = len(misses) + len(requested_ids) - self.max_cache_size
        if overflow > 0:
            misses.sort(key=lambda p: p.stat().st_atime)
            for p in misses[:overflow]:
                try:
                    p.unlink()
                except Exception as error:
                    logger.warning("Failed to remove cache file at {path} with error: {e}", path=p, e=error)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the component to a dictionary."""

        s3_key_generation_function_name = (
            serialize_callable(self.s3_key_generation_function) if self.s3_key_generation_function else None
        )

        return default_to_dict(
            self,
            aws_access_key_id=self.aws_access_key_id,
            aws_secret_access_key=self.aws_secret_access_key,
            aws_session_token=self.aws_session_token,
            aws_region_name=self.aws_region_name,
            aws_profile_name=self.aws_profile_name,
            boto3_config=self.boto3_config,
            file_root_path=str(self.file_root_path),
            max_workers=self.max_workers,
            max_cache_size=self.max_cache_size,
            file_extensions=self.file_extensions,
            file_name_meta_key=self.file_name_meta_key,
            s3_key_generation_function=s3_key_generation_function_name,
            s3_bucket_name_env=self.s3_bucket_name_env,
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "S3Downloader":
        """
        Deserializes the component from a dictionary.

        :param data:
            Dictionary to deserialize from.
        :returns:
            Deserialized component.
        """
        s3_key_generation_function_name = data["init_parameters"].get("s3_key_generation_function")
        if s3_key_generation_function_name:
            data["init_parameters"]["s3_key_generation_function"] = deserialize_callable(
                s3_key_generation_function_name
            )
        return default_from_dict(cls, data)
