# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

import io
import os
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from haystack import Document, component, logging
from haystack.components.converters.utils import get_bytestream_from_source, normalize_metadata
from haystack.dataclasses import ByteStream

from tika import parser as tika_parser

logger = logging.getLogger(__name__)


class XHTMLParser(HTMLParser):
    """
    Custom parser to extract pages from Tika XHTML content.
    """

    def __init__(self) -> None:
        """
        Initialize the XHTMLParser.
        """
        super().__init__()
        self.ingest = True
        self.pages = [""]
        # Tika sends the document as a first XHTML document, followed by one per embedded file
        self.in_main_body = True
        self.first_div_end: int | None = None  # where the first closed div of the current main body page ends

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """
        Identify the start of a page div.

        :param tag: The HTML tag name.
        :param attrs: The HTML tag attributes.
        """
        if tag == "div" and any(attr == "class" and value == "page" for attr, value in attrs):
            # the first page of the document also takes the text in front of its div
            if not self.in_main_body or self.first_div_end is not None:
                self._trim_page()
                self.pages.append("")
            self.ingest = True

    def handle_endtag(self, tag: str) -> None:
        """
        Identify the end of a div or of the body.

        :param tag: The HTML tag name.
        """
        if self.in_main_body:
            # keep all the text of the document itself
            if tag == "div" and self.first_div_end is None:
                self.first_div_end = len(self.pages[-1])
            elif tag == "body":
                self._trim_page()
                self.in_main_body = self.ingest = False
        elif tag in ("div", "body"):
            # in embedded files, only keep the text of pages
            self.ingest = False

    def handle_data(self, data: str) -> None:
        """
        Populate the page content.

        :param data: The text content of an HTML node.
        """
        if self.ingest:
            self.pages[-1] += data

    def _trim_page(self) -> None:
        """
        Drop the whitespace that follows the first closed div of a page, if no text comes after it.
        """
        if self.first_div_end is not None and not self.pages[-1][self.first_div_end :].strip():
            self.pages[-1] = self.pages[-1][: self.first_div_end]
        self.first_div_end = None


@component
class TikaDocumentConverter:
    """
    Converts files of different types to Documents using Apache Tika.

    This component uses [Apache Tika](https://tika.apache.org/) for parsing the files and, therefore,
    requires a running Tika server.
    Use a Tika 3.x server; the `tika` Python client does not yet support Tika Server 4.x.
    For more options on running Tika,
    see the [official documentation](https://github.com/apache/tika-docker/blob/main/README.md#usage).

    Usage example:
    ```python
    from haystack_integrations.components.converters.tika import TikaDocumentConverter
    from datetime import datetime

    converter = TikaDocumentConverter()
    results = converter.run(
        sources=["sample.docx", "my_document.rtf", "archive.zip"],
        meta={"date_added": datetime.now().isoformat()}
    )
    documents = results["documents"]

    print(documents[0].content)
    # >> 'This is a text from the docx file.'
    ```
    """

    def __init__(self, tika_url: str = "http://localhost:9998/tika", store_full_path: bool = False) -> None:
        """
        Create a TikaDocumentConverter component.

        :param tika_url: Tika server URL.
        :param store_full_path:
            If True, the full path of the file is stored in the metadata of the document.
            If False, only the file name is stored.
        """
        self.tika_url = tika_url
        self.store_full_path = store_full_path

    @component.output_types(documents=list[Document])
    def run(
        self, sources: list[str | Path | ByteStream], meta: dict[str, Any] | list[dict[str, Any]] | None = None
    ) -> dict[str, list[Document]]:
        """
        Convert files to Documents.

        :param sources: List of file paths or ByteStream objects.
        :param meta:
            Optional metadata to attach to the Documents.
            This value can be either a list of dictionaries or a single dictionary.
            If it's a single dictionary, its content is added to the metadata of all produced Documents.
            If it's a list, the length of the list must match the number of sources, because the two lists will
            be zipped.
            If `sources` contains ByteStream objects, their `meta` will be added to the output Documents.
        :returns:
            A dictionary with the following keys:
            - `documents`: Created Documents
        """
        documents = []
        meta_list = normalize_metadata(meta=meta, sources_count=len(sources))

        for source, metadata in zip(sources, meta_list, strict=True):
            try:
                bytestream = get_bytestream_from_source(source)
            except Exception as e:
                logger.warning("Could not read {source}. Skipping it. Error: {error}", source=source, error=e)
                continue
            try:
                # we extract the content as XHTML to preserve the structure of the document as much as possible
                # this works for PDFs, but does not work for other file types (DOCX)
                xhtml_content = tika_parser.from_buffer(
                    io.BytesIO(bytestream.data), serverEndpoint=self.tika_url, xmlContent=True
                )["content"]
                xhtml_parser = XHTMLParser()
                xhtml_parser.feed(xhtml_content)
                # restore words hyphened to the next line
                text = "\f".join(page.replace("-\n", "") for page in xhtml_parser.pages)
            except Exception as conversion_e:
                logger.warning(
                    "Failed to extract text from {source}. Skipping it. Error: {error}",
                    source=source,
                    error=conversion_e,
                )
                continue

            merged_metadata = {**bytestream.meta, **metadata}

            if not self.store_full_path and (file_path := bytestream.meta.get("file_path")):
                merged_metadata["file_path"] = os.path.basename(file_path)

            document = Document(content=text, meta=merged_metadata)
            documents.append(document)
        return {"documents": documents}
