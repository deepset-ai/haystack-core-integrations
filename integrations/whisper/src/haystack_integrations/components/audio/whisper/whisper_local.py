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
                the document is the transcription text, and the document's metadata contains the values returned by
                the Whisper model, such as the alignment data and the path to the audio file used
                for the transcription, along with any metadata from a ByteStream source.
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
        transcriptions = self._raw_transcribe(sources, **kwargs)
        documents = []
        for source, (path, transcript) in zip(sources, transcriptions, strict=True):
            source_meta = source.meta.copy() if isinstance(source, ByteStream) else {}
            if source_meta.get("file_path") is not None:
                source_meta["file_path"] = str(source_meta["file_path"])
            content = transcript.pop("text")
            doc = Document(content=content, meta={**source_meta, "audio_file": str(path), **transcript})
            documents.append(doc)
        return documents

    def _get_path(self, source: str | Path | ByteStream) -> Path:
        if isinstance(source, (Path, str)):
            return Path(source)

        potential_path = source.meta.get("file_path")
        if potential_path is not None:
            return Path(potential_path)
        with tempfile.NamedTemporaryFile(delete=False) as fp:
            path = Path(fp.name)
            source.to_file(path)
        return path

    def _raw_transcribe(
        self, sources: list[str | Path | ByteStream], **kwargs: Any
    ) -> list[tuple[Path, dict[str, Any]]]:
        """
        Transcribes the given audio files. Returns the output of the model, a dictionary, for each input file.

        For the supported audio formats, languages, and other parameters, see the
        [Whisper API documentation](https://platform.openai.com/docs/guides/speech-to-text) and the official Whisper
        [github repo](https://github.com/openai/whisper).

        :param sources:
            A list of paths or binary streams to transcribe.
        :returns:
            A list of (path, transcription) pairs, one per source in input order.
        """
        self.warm_up()
        assert self._model is not None  # noqa: S101

        return_segments = kwargs.pop("return_segments", False)
        transcriptions = []

        for source in sources:
            path = self._get_path(source)

            transcription = self._model.transcribe(str(path), **kwargs)

            if not return_segments:
                transcription.pop("segments", None)

            transcriptions.append((path, transcription))

        return transcriptions
