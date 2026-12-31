# Changelog

## [integrations/anthropic-v8.2.3] - 2026-12-30

### 🐛 Bug Fixes

- Anthropic - do not add spaces between text blocks (#4609)


## [integrations/anthropic-v8.2.2] - 2026-12-28

### 🐛 Bug Fixes

- Anthropic - replay streamed thinking blocks with empty text (#4560)

## [integrations/anthropic-v8.2.0] - 2026-11-23

### 🚀 Features

- Support text files in FileContent for AnthropicChatGenerator (#4305)

### 🐛 Bug Fixes

- Update default Anthropic model from claude-sonnet-4-5 to claude-sonnet-5-5 (#4289)


## [integrations/anthropic-v8.1.0] - 2026-11-09

### 🚀 Features

- Add tools_strict to Anthropic and Amazon Bedrock chat generators (#4113)
- Add cache_control support to Anthropic and Amazon Bedrock chat generators (#4213)


## [integrations/anthropic-v8.0.1] - 2026-10-23

### 🐛 Bug Fixes

- Anthropic - fix type error in MessageParam creation (#4152)


## [integrations/anthropic-v8.0.0] - 2026-10-16

### 📚 Documentation

- Use Microsoft Foundry naming in AnthropicFoundryChatGenerator docstrings (#4093)

### 🧪 Testing

- Test compatible integrations with Python 3.15; update pyproject (#4104)

### 🧹 Chores

- [**breaking**] Drop Python 3.10 support (#4105)


## [integrations/anthropic-v7.0.0] - 2026-10-12

### 🐛 Bug Fixes

- [**breaking**] Forward full usage in Anthropic streaming responses (#4089)

### 🧹 Chores

- Drop redundant deserialize_secrets_inplace calls in integrations requiring haystack-ai>=2.23 (#4058)


## [integrations/anthropic-v6.3.0] - 2026-10-01

### 🚜 Refactor

- Generalize flattened generation_kwargs for tool_choice/thinking/output_config (#4028)


## [integrations/anthropic-v6.2.0] - 2026-09-24

### 🚀 Features

- Add thinking_display flattened generation_kwarg to Anthropic and Bedrock chat generators (#3993)


## [integrations/anthropic-v6.1.0] - 2026-09-22

### 🐛 Bug Fixes

- Anthropic - respect an empty runtime tools list (#3977)
- Drop Anthropic tool calls truncated at max_tokens and raise the default limit (#3982)

### 🧹 Chores

- Refresh Anthropic model lists and expose service_tierupdates (#3983)


## [integrations/anthropic-v6.0.1] - 2026-09-14

### 🐛 Bug Fixes

- Anthropic - allow empty assistant messages (#3952)


## [integrations/anthropic-v6.0.0] - 2026-09-03

### 🚀 Features

- [**breaking**] Anthropic - lifecycle handling (#3906)

### ⚙️ CI

- Improve changelog generation; fix existing changelogs (#3883)

### 🧹 Chores

- [**breaking**] Remove deprecated `AnthropicGenerator` (use `AnthropicChatGenerator` instead) (#3884)


## [integrations/anthropic-v5.17.0] - 2026-08-31

### 🚀 Features

- *(anthropic)* Add AnthropicTokenCounter (#3864)


## [integrations/anthropic-v5.16.0] - 2026-08-24

### 🚀 Features

- Feat (anthropic): add file content support to tool result (#3827)

### 🐛 Bug Fixes

- Fix new issues raised by ruff 0.16.0 (#3670)
- *(anthropic)* Include cached tokens in the OpenAI-compatible prompt_tokens (#3717)
- Standardize license files (#3771)

### 🧪 Testing

- Refactor Anthropic test suite (#3616)

### 🧹 Chores

- Clarify how generation_kwargs passed in run are handled (#3805)


## [integrations/anthropic-v5.15.0] - 2026-07-17

### 🚀 Features

- *(anthropic)* Add anthropic_server_tools to AnthropicChatGenerator (#3386)


## [integrations/anthropic-v5.14.0] - 2026-07-09

### 🐛 Bug Fixes

- Replace in-place dataclass mutations in anthropic, llama_cpp, olama, pinecone tests (#3551)

### 🧪 Testing

- Make Tool/Agent serialization assertions version-agnostic for Haystack 2.x/3.x (#3533)

### 🧹 Chores

- Support sync streaming callbacks in async contexts for Haystack 2.x/3.x compatibility (#3534)


## [integrations/anthropic-v5.13.0] - 2026-07-02

### 🧹 Chores

- Add none option to adaptive_thinking_effort (#3527)


## [integrations/anthropic-v5.12.0] - 2026-07-02

### 🚀 Features

- Support disabled thinking for Claude Sonnet 5 with flattened generation kwargs (#3526)


## [integrations/anthropic-v5.11.0] - 2026-06-16

### 🐛 Bug Fixes

- Change default model in `AnthropicGenerator` to Sonnet 4.5 (#3447)


## [integrations/anthropic-v5.10.0] - 2026-06-04

### 🚀 Features

- Anthropic - accept str as ChatGenerator input; deprecate generator (#3399)

### 🧪 Testing

- Fix unit test in anthropic tests (#3382)


## [integrations/anthropic-v5.9.0] - 2026-05-12

### 🚀 Features

- Support adaptive_thinking_effort flat param for Claude (#3297)


## [integrations/anthropic-v5.8.0] - 2026-04-28

### 🚀 Features

- Add anthropic foundry support (#3238)

### 🧪 Testing

- Test compatible integrations with python 3.14; update pyproject (#3001)
- Track test coverage for all integrations (#3065)
- Add explicit integration test for structured output (#3226)

### 🧹 Chores

- Add missing -> None return type annotations to anthropic __init__ methods (#2972)
- Enforce ruff docstring rules (D102/D103/D205/D209/D213/D417/D419) in first 10 integrations (#3008)


## [integrations/anthropic-v5.7.0] - 2026-03-13

### 🌀 Miscellaneous

- Feat: List supported models for `AnthropicChatGenerator` (#2958)

## [integrations/anthropic-v5.6.1] - 2026-03-12

### 🧹 Chores

- AnthropicVertexChatGenerator - add SUPPORTED_MODELS docstring (#2954)


## [integrations/anthropic-v5.6.0] - 2026-03-11

### 🚀 Features

- *(anthropic)* Add SUPPORTED_MODELS to AnthropicVertexChatGenerator (#2932)


## [integrations/anthropic-v5.5.0] - 2026-03-09

### 🚀 Features

- *(anthropic)* Allow output_config in AnthropicChatGenerator generation kwargs (#2931)


## [integrations/anthropic-v5.4.0] - 2026-02-24

### 🚀 Features

- Anthropic - support `FileContent` (#2867)

### 📚 Documentation

- Simplify pydoc configs (#2855)

### 🧪 Testing

- Remove redacted thinking test due Claude 3.7 Sonnet retirement (#2863)


## [integrations/anthropic-v5.3.0] - 2026-02-18

### 🚀 Features

- Use StreamingChunk.reasoning field for Anthropic thinking content (#2849)


## [integrations/anthropic-v5.2.0] - 2026-01-27

### 🚀 Features

- Anthropic - support images in tool results (#2769)


## [integrations/anthropic-v5.1.1] - 2026-01-15

### 🐛 Bug Fixes

- None value handling of flattened generation kwargs for AnthropicChatGenerator (#2753)


## [integrations/anthropic-v5.1.0] - 2026-01-13

### 🚀 Features

- Support flattened generation_kwargs with AnthropicChatGenerator (#2740)


## [integrations/anthropic-v5.0.0] - 2026-01-09

### 🧹 Chores

- Remove Readme API CI workflow and configs (#2573)
- Make fmt command more forgiving (#2671)
- [**breaking**] Anthropic - drop Python 3.9 and use X|Y typing (#2688)


## [integrations/anthropic-v4.6.0] - 2025-11-26


### 🧹 Chores

- Update anthropic default model (#2551)

### 🌀 Miscellaneous

- Adopt PEP 585 type hinting (part 1) (#2509)

## [integrations/anthropic-v4.5.1] - 2025-11-11

### ⚙️ CI

- Change pytest command (#2475)


## [integrations/anthropic-v4.5.0] - 2025-10-22

### 🚀 Features

- `AnthropicChatGenerator` update tools param to ToolsType  (#2417)

### 📚 Documentation

- Add pydoc configurations for Docusaurus (#2411)

## [integrations/anthropic-v4.4.0] - 2025-09-15

### 🚀 Features

- `AnthropicChatGenerator`- refine reasoning support (#2230)


### 🧹 Chores

- Standardize readmes - part 1 (#2202)
- Standardize readmes - part 2 (#2205)
- Fix linting in Anthropic (#2251)

## [integrations/anthropic-v4.3.0] - 2025-08-18

### 🚀 Features

- Add multimodal support to AnthropicChatGenerator (#2186)


## [integrations/anthropic-v4.2.1] - 2025-08-11

### 🐛 Bug Fixes

- Add `input_tokens` in usage of Anthropic messages (#2173)


## [integrations/anthropic-v4.2.0] - 2025-08-07

### 🐛 Bug Fixes

- Error in `ToolCallDelta.index` for parallel tool calling (#2154)


## [integrations/anthropic-v4.1.0] - 2025-08-05

### 🚀 Features

- Adopt new `StreamingChunk` in Anthropic (#2096)

### 🌀 Miscellaneous

- Fix/prompt caching support (#2051)

## [integrations/anthropic-v3.1.0] - 2025-07-04

### 🚀 Features

- Pass `component_info`to `StreamingChunk` in `AnthropicChatGenerator` (#2056)


## [integrations/anthropic-v3.0.0] - 2025-06-30

### 🚀 Features

- [**breaking**] Anthopic model update to `claude-sonnet-4-20250514` (#2022)

### 🐛 Bug Fixes

- Anthropic reports input tokens in first message delta (#2001)

### 🧹 Chores

- Improve typing for select_streaming_callback (#2008)


## [integrations/anthropic-v2.7.0] - 2025-06-25

### 🚀 Features

- Add `timeout`, `max_retries` to all generators and async support to `AnthropicVertexChatGenerator` (#1952)

### 🧹 Chores

- Remove black (#1985)


## [integrations/anthropic-v2.6.1] - 2025-06-16

### 🌀 Miscellaneous

- Fix: `AnthropicChatGenerator` now properly can call tools that have no arguments when streaming is enabled (#1950)

## [integrations/anthropic-v2.6.0] - 2025-06-13

### 🐛 Bug Fixes

- Fix Anthropic types + add py.typed (#1940)

### 🧹 Chores

- Align core-integrations Hatch scripts (#1898)
- Update md files for new hatch scripts (#1911)


## [integrations/anthropic-v2.5.0] - 2025-05-28

### 🚀 Features

- AnthropicChatGenerator - add Toolset support (#1787)


## [integrations/anthropic-v2.4.2] - 2025-05-27

### 📚 Documentation

- ChatMessage examples (#1752)

### 🧪 Testing

- Anthropic - add `server_tool_use` to `usage` (#1717)
- Add service_tier to test_convert_anthropic_chunk_to_streaming_chunk (#1778)

### 🌀 Miscellaneous

- Add pins for Anthropic (#1811)

## [integrations/anthropic-v2.4.1] - 2025-04-09


### 🧪 Testing

- Update tool serialization in tests to include `inputs_from_state` and `outputs_to_state` (#1581)

### ⚙️ CI

- Review testing workflows (#1541)

### 🧹 Chores

- Update ChatGenerators with `deserialize_tools_or_toolset_inplace` (#1623)

### 🌀 Miscellaneous

- Improve `streaming_callback` type and use async version in `run_async` (#1579)
- Test: Update tests to check for `outputs_to_string` in Tool when running haystack-ai>=2.12 (#1585)

## [integrations/anthropic-v2.4.0] - 2025-03-06

### 🚀 Features

- Support extended thinking mode with AnthropicGenerator (#1455)


## [integrations/anthropic-v2.3.0] - 2025-03-05

### 🚀 Features

- Support thinking parameter in Anthropic generators (#1473)


## [integrations/anthropic-v2.2.1] - 2025-03-05

### 🐛 Bug Fixes

- Apply ddtrace workaround to chat generator (#1470)


## [integrations/anthropic-v2.2.0] - 2025-03-05

### 🚀 Features

- Adding async run to `AnthropicChatGenerator` (#1461)

### 🐛 Bug Fixes

- Update serialization/deserialization tests to add new parameter `connection_type_validation` (#1464)


## [integrations/anthropic-v2.1.0] - 2025-03-03

### 🐛 Bug Fixes

- Workaround for Anthropic streaming with ddtrace (#1454) (#1456)

### 🧹 Chores

- Remove Python 3.8 support (#1421)

### 🌀 Miscellaneous

- Chore: remove `jsonschema` dependency from `default` environment (#1368)

## [integrations/anthropic-v2.0.0] - 2025-01-20

### 🌀 Miscellaneous

- Test: remove tests involving serialization of lambdas (#1281)
- Test: remove more tests involving serialization of lambdas (#1285)
- Feat: Anthropic - support for Tools + refactoring (#1300)

## [integrations/anthropic-v1.2.1] - 2024-12-18

### 🐛 Bug Fixes

- Make Anthropic compatible with new `ChatMessage`; fix prompt caching tests (#1252)

### 🧹 Chores

- Fix linting/isort (#1215)

### 🌀 Miscellaneous

- Docs: add AnthropicVertexChatGenerator to pydoc (#1221)
- Chore: use `text` instead of `content` for `ChatMessage` in Cohere and Anthropic (#1237)

## [integrations/anthropic-v1.2.0] - 2024-11-21

### ⚙️ CI

- Adopt uv as installer (#1142)

### 🧹 Chores

- Update ruff linting scripts and settings (#1105)

### 🌀 Miscellaneous

- Add AnthropicVertexChatGenerator component (#1192)

## [integrations/anthropic-v1.1.0] - 2024-09-20

### 🚀 Features

- Add Anthropic prompt caching support, add example (#1006)

### 🌀 Miscellaneous

- Chore: Update Anthropic example, use ChatPromptBuilder properly (#978)

## [integrations/anthropic-v1.0.0] - 2024-08-12

### 🐛 Bug Fixes

- Replace DynamicChatPromptBuilder with ChatPromptBuilder (#940)

### 🚜 Refactor

- Change meta data fields (#911)

### 🧪 Testing

- Do not retry tests in `hatch run test` command (#954)


## [integrations/anthropic-v0.4.1] - 2024-07-17

### 🧹 Chores

- Update ruff invocation to include check parameter (#853)

### 🌀 Miscellaneous

- Ci: install `pytest-rerunfailures` where needed; add retry config to `test-cov` script (#845)
- Add meta deprecration warning (#910)

## [integrations/anthropic-v0.4.0] - 2024-06-21

### 🚀 Features

- Update Anthropic default models, pydocs (#839)

### ⚙️ CI

- Retry tests to reduce flakyness (#836)

## [integrations/anthropic-v0.3.0] - 2024-06-18

### 🚀 Features

- Update Anthropic/Cohere for tools use (#790)

### 🌀 Miscellaneous

- Remove references to Python 3.7 (#601)
- Chore: add license classifiers (#680)
- Chore: change the pydoc renderer class (#718)
- Docs: add missing api references (#728)

## [integrations/anthropic-v0.2.0] - 2024-03-15

### 🌀 Miscellaneous

- Docs: Replace amazon-bedrock with anthropic in readme (#584)
- Chore: Use the correct sonnet model name (#587)

## [integrations/anthropic-v0.1.0] - 2024-03-15

### 🚀 Features

- Add AnthropicGenerator and AnthropicChatGenerator (#573)

<!-- generated by git-cliff -->
