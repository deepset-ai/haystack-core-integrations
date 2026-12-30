# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import tempfile
from pathlib import Path
from typing import Any, Literal, get_args

from haystack import Document, component, default_from_dict, default_to_dict
from haystack.dataclasses import ByteStream
from haystack.lazy_imports import LazyImport
from haystack.utils import ComponentDevice

with LazyImport("Run 'pip install \"openai-whisper>=20231106\"' to install whisper.") as whisper_import:
    import whisper

WhisperLocalModel = Literal[
    "base",
    "base.en",
    "large",
    "large-v1",
    "large-v2",
    "large-v3",
    "medium",
    "medium.en",
    "small",
    "small.en",
    "tiny",
    "tiny.en",
]


@component
class LocalWhisperTranscriber:
    """
    Transcribes audio files using OpenAI's Whisper model on your local machine.

    For the supported audio formats, languages, and other parameters, see the
    [Whisper API documentation](https://platform.openai.com/docs/guides/speech-to-text) and the official Whisper
    [GitHub repository](https://github.com/openai/whisper).

    ### Usage example

    ```python
    from haystack_integrations.components.audio.whisper import LocalWhisperTranscriber

    whisper = LocalWhisperTranscriber(model="small")
    whisper.warm_up()
    transcription = whisper.run(sources=["path/to/audio/file"])
    ```
    """

    def __init__(
        self,
        model: WhisperLocalModel = "large",
        device: ComponentDevice | None = None,
        whisper_params: dict[str, Any] | None = None,
    ) -> None:
        """
        Creates an instance of the LocalWhisperTranscriber component.

        :param model:
            The name of the model to use. Set to one of the following models:
            "tiny", "base", "small", "medium", "large" (default).
            For details on the models and their modifications, see the
            [Whisper documentation](https://github.com/openai/whisper?tab=readme-ov-file#available-models-and-languages).
        :param device:
            The device for loading the model. If `None`, automatically selects the default device.
        """
        whisper_import.check()
        if model not in get_args(WhisperLocalModel):
            msg = f"Model name '{model}' not recognized. Choose one among: {', '.join(get_args(WhisperLocalModel))}."
            raise ValueError(msg)
        self.model = model
        self.whisper_params = whisper_params or {}
        self.device = ComponentDevice.resolve_device(device)
        self._model = None

    def warm_up(self) -> None:
        """
        Loads the model in memory.
        """
        if self._model is None:
            self._model = whisper.load_model(self.model, device=self.device.to_torch())

    def to_dict(self) -> dict[str, Any]:
        """
        Serializes the component to a dictionary.

        :returns:
            Dictionary with serialized data.
        """
        return default_to_dict(self, model=self.model, device=self.device, whisper_params=self.whisper_params)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LocalWhisperTranscriber":
        """
        Deserializes the component from a dictionary.

        :param data:
            The dictionary to deserialize from.
        :returns:
            The deserialized component.
        """
        return default_from_dict(cls, data)

    @component.output_types(documents=list[Document])
    def run(
        self, sources: list[str | Path | ByteStream], whisper_params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """
        Transcribes a list of audio files into a list of documents.

        :param sources:
            A list of paths or binary streams to transcribe.
        :param whisper_params:
            For the supported audio formats, languages, and other parameters, see the
            [Whisper API documentation](https://platform.openai.com/docs/guides/speech-to-text) and the official Whisper
            [GitHup repo](https://github.com/openai/whisper).

        :returns: A dictionary with the following keys:
            - `documents`: A list of documents where each document is a transcribed audio file. The content of
                the document is the transcription text, and the document's metadata contains the metadata of the
                `ByteStream`, if any, the values returned by the Whisper model, such as the alignment data, and
                `audio_file`, the path to the audio file. For a `ByteStream`, `audio_file` is the `file_path` in its
                metadata or, if missing, the temporary file its data was written to.
        """
        self.warm_up()
        assert self._model is not None  # noqa: S101

        if whisper_params is None:
            whisper_params = self.whisper_params

        documents = self._transcribe(sources, **whisper_params)
        return {"documents": documents}

    def _transcribe(self, sources: list[str | Path | ByteStream], **kwargs: Any) -> list[Document]:
        """
        Transcribes the audio files into a list of Documents, one for each input file.

        For the supported audio formats, languages, and other parameters, see the
        [Whisper API documentation](https://platform.openai.com/docs/guides/speech-to-text) and the official Whisper
        [github repo](https://github.com/openai/whisper).

        :param sources:
            A list of paths or binary streams to transcribe.
        :returns:
            A list of Documents, one for each file.
        """
        self.warm_up()
        assert self._model is not None  # noqa: S101

        return_segments = kwargs.pop("return_segments", False)
        documents = []

        for source in sources:
            path, is_temporary = self._get_path(source)
            meta: dict[str, Any] = {}
            audio_file = str(path)
            if isinstance(source, ByteStream):
                meta = dict(source.meta)
                if meta.get("file_path") is not None:
                    meta["file_path"] = audio_file = str(meta["file_path"])

            try:
                transcript = self._model.transcribe(str(path), **kwargs)
            finally:
                if is_temporary:
                    path.unlink(missing_ok=True)

            if not return_segments:
                transcript.pop("segments", None)

            content = transcript.pop("text")
            documents.append(Document(content=content, meta={**meta, "audio_file": audio_file, **transcript}))

        return documents

    @staticmethod
    def _get_path(source: str | Path | ByteStream) -> tuple[Path, bool]:
        """
        Returns the path of the audio file to transcribe and whether it must be deleted after the transcription.

        The data of a `ByteStream` is always written to a temporary file, because `file_path` in its metadata may not
        exist on this machine or may have different content. The temporary file is only kept if there is no `file_path`,
        since the document then refers to it in `audio_file`.
        """
        if isinstance(source, (Path, str)):
            return Path(source), False

        file_path = source.meta.get("file_path")
        suffix = Path(file_path).suffix if file_path is not None else None
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as fp:
            fp.write(source.data)
        return Path(fp.name), file_path is not None
