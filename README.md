# Repository Coverage (qdrant)

[Full report](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-qdrant/htmlcov/index.html)

| Name                                                                              |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|---------------------------------------------------------------------------------- | -------: | -------: | -------: | -------: | ------: | --------: |
| src/haystack\_integrations/components/retrievers/qdrant/multivector\_retriever.py |       44 |        0 |        6 |        0 |    100% |           |
| src/haystack\_integrations/components/retrievers/qdrant/retriever.py              |      130 |        0 |       12 |        0 |    100% |           |
| src/haystack\_integrations/components/retrievers/qdrant/utils.py                  |       17 |        0 |        6 |        0 |    100% |           |
| src/haystack\_integrations/document\_stores/qdrant/converters.py                  |       51 |        0 |       22 |        0 |    100% |           |
| src/haystack\_integrations/document\_stores/qdrant/document\_store.py             |      879 |      217 |      254 |       28 |     73% |428-429, 445-446, 473-474, 480-481, 531-533, 539-540, 572-582, 617-640, 652-675, 761-\>753, 778-\>777, 780-\>777, 799-\>796, 801-\>796, 803, 809-\>796, 853-901, 918-965, 982-996, 1036-1050, 1094, 1119, 1160-\>1150, 1204-\>1194, 1241-1245, 1279-1283, 1319-1323, 1363-1367, 1417-1423, 1473-1479, 1524-1549, 1564-1589, 1605-1622, 1636-1653, 1718-1730, 1781-1790, 1837, 1894-1898, 2036-2049, 2100-2110, 2157, 2211-2215, 2318-2323, 2338-2343, 2497, 2540, 2565-2573, 2593-2601, 2791-2792, 2851-2852, 2859-2860 |
| src/haystack\_integrations/document\_stores/qdrant/filters.py                     |      128 |       10 |       62 |       11 |     89% |48-\>40, 52-\>40, 74, 80, 86, 105, 133-134, 182, 194, 206, 218 |
| **TOTAL**                                                                         | **1249** |  **227** |  **362** |   **39** | **80%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/deepset-ai/haystack-core-integrations/python-coverage-comment-action-data-qdrant/badge.svg)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-qdrant/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/deepset-ai/haystack-core-integrations/python-coverage-comment-action-data-qdrant/endpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-qdrant/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fdeepset-ai%2Fhaystack-core-integrations%2Fpython-coverage-comment-action-data-qdrant%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-qdrant/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.