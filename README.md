# Repository Coverage (google_genai)

[Full report](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-google_genai/htmlcov/index.html)

| Name                                                                                                 |    Stmts |     Miss |   Branch |   BrPart |   Cover |   Missing |
|----------------------------------------------------------------------------------------------------- | -------: | -------: | -------: | -------: | ------: | --------: |
| src/haystack\_integrations/common/google\_genai/utils.py                                             |       39 |        2 |       14 |        2 |     92% |19-20, 25-\>exit, 38-\>exit |
| src/haystack\_integrations/components/embedders/google\_genai/document\_embedder.py                  |      118 |        6 |       38 |        5 |     93% |251, 261, 284, 294, 352-356 |
| src/haystack\_integrations/components/embedders/google\_genai/multimodal\_document\_embedder.py      |      176 |        8 |       64 |        7 |     94% |393-394, 416, 437-\>410, 460, 470-471, 474-479, 481-\>454 |
| src/haystack\_integrations/components/embedders/google\_genai/text\_embedder.py                      |       64 |        8 |       12 |        1 |     88% |207, 232-233, 251-256 |
| src/haystack\_integrations/components/generators/google\_genai/chat/chat\_generator.py               |      188 |        0 |       46 |        1 |     99% | 430-\>432 |
| src/haystack\_integrations/components/generators/google\_genai/chat/interactions\_chat\_generator.py |      124 |        0 |       28 |        3 |     98% |219-\>exit, 225-\>exit, 407-\>400 |
| src/haystack\_integrations/components/generators/google\_genai/chat/interactions\_utils.py           |      258 |        6 |      136 |        7 |     97% |229-233, 242-243, 248-\>246, 258-259, 566-\>569, 578-\>580, 580-\>582 |
| src/haystack\_integrations/components/generators/google\_genai/chat/utils.py                         |      318 |       23 |      184 |       19 |     90% |238-239, 283-285, 293-\>302, 321-\>326, 366-368, 441-\>327, 504, 514-516, 581, 591-\>593, 594-599, 603-604, 620, 638, 643-644, 728-\>699, 793-\>799, 799-\>785, 809, 815 |
| src/haystack\_integrations/token\_counters/google\_genai/token\_counter.py                           |       58 |        3 |       18 |        3 |     92% |92, 146-147, 156-\>exit |
| **TOTAL**                                                                                            | **1343** |   **56** |  **540** |   **48** | **94%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/deepset-ai/haystack-core-integrations/python-coverage-comment-action-data-google_genai/badge.svg)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-google_genai/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/deepset-ai/haystack-core-integrations/python-coverage-comment-action-data-google_genai/endpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-google_genai/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fdeepset-ai%2Fhaystack-core-integrations%2Fpython-coverage-comment-action-data-google_genai%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/deepset-ai/haystack-core-integrations/blob/python-coverage-comment-action-data-google_genai/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.