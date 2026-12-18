# Repository Coverage (amazon_bedrock-combined)

[Full report](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-amazon_bedrock-combined/htmlcov/index.html)

| Name                                                                                           |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|----------------------------------------------------------------------------------------------- | -------: | -------: | -------: | -------: | ------: | --------: |
| src/haystack\_integrations/common/amazon\_bedrock/errors.py                                    |        4 |        0 |        0 |        0 |    100% |           |
| src/haystack\_integrations/common/amazon\_bedrock/utils.py                                     |       21 |        0 |        4 |        0 |    100% |           |
| src/haystack\_integrations/common/s3/errors.py                                                 |        3 |        0 |        0 |        0 |    100% |           |
| src/haystack\_integrations/common/s3/utils.py                                                  |       51 |        0 |        8 |        0 |    100% |           |
| src/haystack\_integrations/components/downloaders/s3/s3\_downloader.py                         |      117 |        3 |       22 |        1 |     97% |190, 285-286 |
| src/haystack\_integrations/components/embedders/amazon\_bedrock/document\_embedder.py          |      115 |        4 |       28 |        1 |     97% |202, 257-259 |
| src/haystack\_integrations/components/embedders/amazon\_bedrock/document\_image\_embedder.py   |      141 |        2 |       38 |        1 |     98% |   311-312 |
| src/haystack\_integrations/components/embedders/amazon\_bedrock/text\_embedder.py              |       75 |        1 |       20 |        1 |     98% |       176 |
| src/haystack\_integrations/components/embedders/amazon\_bedrock/utils.py                       |       16 |        0 |        8 |        0 |    100% |           |
| src/haystack\_integrations/components/generators/amazon\_bedrock/chat/chat\_generator.py       |      215 |        7 |       64 |        2 |     97% |660-661, 746-747, 758-760 |
| src/haystack\_integrations/components/generators/amazon\_bedrock/chat/utils.py                 |      352 |        6 |      214 |       17 |     96% |102, 141, 286-287, 316-\>314, 422-\>415, 468-469, 519-\>521, 570-\>634, 572-\>634, 604-\>590, 607-\>590, 610-\>608, 616-\>623, 661-\>744, 705-\>744, 735-\>737, 741-\>744 |
| src/haystack\_integrations/components/rankers/amazon\_bedrock/ranker.py                        |       89 |        0 |       18 |        0 |    100% |           |
| src/haystack\_integrations/components/retrievers/amazon\_bedrock/knowledge\_base\_retriever.py |       91 |        7 |       28 |        5 |     90% |28, 30, 32, 34, 36, 205-206 |
| src/haystack\_integrations/token\_counters/amazon\_bedrock/token\_counter.py                   |       65 |        2 |       14 |        1 |     96% |   151-152 |
| **TOTAL**                                                                                      | **1355** |   **32** |  **466** |   **29** | **97%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/deepset-ai/haystack-core-integrations/python-coverage-comment-action-data-amazon_bedrock-combined/badge.svg)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-amazon_bedrock-combined/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/deepset-ai/haystack-core-integrations/python-coverage-comment-action-data-amazon_bedrock-combined/endpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-amazon_bedrock-combined/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fdeepset-ai%2Fhaystack-core-integrations%2Fpython-coverage-comment-action-data-amazon_bedrock-combined%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-amazon_bedrock-combined/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.