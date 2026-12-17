# Repository Coverage (otari-combined)

[Full report](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-otari-combined/htmlcov/index.html)

| Name                                                                           |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|------------------------------------------------------------------------------- | -------: | -------: | -------: | -------: | ------: | --------: |
| src/haystack\_integrations/common/otari/\_web.py                               |       45 |        0 |       16 |        0 |    100% |           |
| src/haystack\_integrations/common/otari/catalog.py                             |       65 |        0 |       22 |        2 |     98% |59-\>58, 62-\>61 |
| src/haystack\_integrations/common/otari/utils.py                               |       33 |        0 |       12 |        0 |    100% |           |
| src/haystack\_integrations/components/embedders/otari/document\_embedder.py    |       79 |        3 |       18 |        0 |     97% |   225-227 |
| src/haystack\_integrations/components/embedders/otari/text\_embedder.py        |       21 |        0 |        2 |        0 |    100% |           |
| src/haystack\_integrations/components/fetchers/otari/fetcher.py                |       64 |        0 |        6 |        0 |    100% |           |
| src/haystack\_integrations/components/generators/otari/chat/\_headers.py       |       42 |        0 |       24 |        1 |     98% |   54-\>56 |
| src/haystack\_integrations/components/generators/otari/chat/chat\_generator.py |      194 |        7 |       66 |        4 |     96% |57, 73, 440, 542, 614-619 |
| src/haystack\_integrations/components/rankers/otari/ranker.py                  |      103 |        3 |       26 |        2 |     96% |162-163, 250 |
| src/haystack\_integrations/components/websearch/otari/websearch.py             |       41 |        0 |        0 |        0 |    100% |           |
| src/haystack\_integrations/tools/otari/web\_tools.py                           |       68 |        0 |        4 |        0 |    100% |           |
| **TOTAL**                                                                      |  **755** |   **13** |  **196** |    **9** | **98%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/deepset-ai/haystack-core-integrations/python-coverage-comment-action-data-otari-combined/badge.svg)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-otari-combined/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/deepset-ai/haystack-core-integrations/python-coverage-comment-action-data-otari-combined/endpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-otari-combined/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fdeepset-ai%2Fhaystack-core-integrations%2Fpython-coverage-comment-action-data-otari-combined%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-otari-combined/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.