# Changelog

## [integrations/mcp-v3.1.3] - 2026-12-30

### 🐛 Bug Fixes

- MCP - send the server's error text to the LLM instead of the content repr (#4592)


## [integrations/mcp-v3.1.2] - 2026-12-30

### 🐛 Bug Fixes

- *(mcp)* Cancel pending connection workers after initialization timeout (#4588)


## [integrations/mcp-v3.1.1] - 2026-12-23

### 🐛 Bug Fixes

- MCP - use the server's tool description in lazily connected MCPTool (#4555)

### 🧪 Testing

- MCP - adapt serialization test for 2.4.0 (#4518)


## [integrations/mcp-v3.1.0] - 2026-12-17

### 🐛 Bug Fixes

- MCP - follow next_cursor when listing tools (#4455)


## [integrations/mcp-v3.0.1] - 2026-12-11

### 🐛 Bug Fixes

- MCP - do not wrap MCPInvocationError a second time in MCPTool (#4435)

### 📚 Documentation

- Fix import paths in docstring usage examples (#4394)

### 🧪 Testing

- *(mcp)* Clean up workers after simulated shutdown failures (#4381)


## [integrations/mcp-v3.0.0] - 2026-12-08

### 🚀 Features

- Feat!MCP - require issuer in OAuthConfig to pin the authorization server (#4407)

### 🧪 Testing

- *(mcp)* Improve HTTP connection error diagnostic coverage (#4333)


## [integrations/mcp-v2.2.0] - 2026-11-25

### 🚀 Features

- Add tool_descriptions to MCPToolset to override server tool descriptions (#4331)


## [integrations/mcp-v2.1.2] - 2026-11-16

### 🐛 Bug Fixes

- MCP - serialize `outputs_to_string` / `outputs_to_state` handlers in `MCPTool` (#4268)


## [integrations/mcp-v2.1.1] - 2026-10-23

### 🐛 Bug Fixes

- MCP - fix lazy `MCPTool` initialization with `inputs_from_state` (#4153)


## [integrations/mcp-v2.1.0] - 2026-10-20

### 🚀 Features

- *(mcp)* Add OAuth 2.0 Client Credentials support for MCP server connections (#3960)


## [integrations/mcp-v2.0.0] - 2026-10-16

### 🧪 Testing

- Test compatible integrations with Python 3.15; update pyproject (#4104)

### 🧹 Chores

- [**breaking**] Drop Python 3.10 support (#4105)


## [integrations/mcp-v1.5.2] - 2026-10-07

### 🐛 Bug Fixes

- MCP - warm_up must reopen connections after close (#4065)

### ⚙️ CI

- Improve changelog generation; fix existing changelogs (#3883)


## [integrations/mcp-v1.5.1] - 2026-09-01

### 🚀 Features

- Support MCP Python SDK v2 - compatibility mode (#3878)

### 🐛 Bug Fixes

- Standardize license files (#3771)

### 🧪 Testing

- MCP - refactor test_toolset_combination for Toolset.__add__ removal (#3877)

### 🧹 Chores

- Re-standardize READMEs (#3768)


## [integrations/mcp-v1.4.1] - 2026-07-29

### 🐛 Bug Fixes

- Fix new issues raised by ruff 0.16.0 (#3670)

### 🧪 Testing

- Trust test modules under Haystack 3.0's deserialization allowlist (#3537)

### 🧹 Chores

- MCP - pin mcp<2.0.0 (#3686)


## [integrations/mcp-v1.4.0] - 2026-06-22

### 🧪 Testing

- Track test coverage for all integrations (#3065)
- Extract method to extract text from mcp result (#3154)
- Added new integrations/mcp tests to harden and increase coverage (#3155)
- Add MCP unit tests (#3176)
- Fix MCP flaky tests (#3200)

### 🧹 Chores

- Improve consistency of integrations folder structure (#3430)
- (mcp) Remove `ToolInvoker` from tests, docstrings and examples (#3474)


## [integrations/mcp-v1.3.0] - 2026-03-24

### 🚀 Features

- Make connection to Stdio MCP servers work on notebooks by redirecting errlog (#3037)

### 📚 Documentation

- Fix some invalid raises directives (#2847)
- Simplify pydoc configs (#2855)

### 🧪 Testing

- Test compatible integrations with python 3.14; update pyproject (#3001)

### 🧹 Chores

- Remove unused allow-direct-references (#2866)
- Add ANN ruff ruleset to llama_cpp, llama_stack, mcp, meta_llama, mistral, mongodb_atlas, nvidia, ollama, openrouter, opensearch (#2991)
- Enforce ruff docstring rules (D102/D103/D205/D209/D213/D417/D419) in integrations 21-30 (#3010)

## [integrations/mcp-v1.2.0] - 2026-01-16

### 🚀 Features

- Add state-based configuration support to MCPToolset (#2689)


### 🧹 Chores

- Remove Readme API CI workflow and configs (#2573)
- Make fmt command more forgiving (#2671)

### 🌀 Miscellaneous

- Chore: Simplify and update mcp examples (#2581)
- Fix: Proper tool validation in mcp (#2654)

## [integrations/mcp-v1.1.0] - 2025-11-12

### 🚀 Features

- Add Agent state-mapping parameters to MCPTool (#2501)


### 🌀 Miscellaneous

- Docs: update syntax in mcp docstrings (#2496)
- Docs: wrap special syntax in mcp docstrings in code ticks (#2499)

## [integrations/mcp-v1.0.0] - 2025-11-07

### 🚀 Features

- MCP add custom header support (#2488)


### ⚙️ CI

- Change pytest command (#2475)

## [integrations/mcp-v0.9.0] - 2025-10-22

### 📚 Documentation

- Add pydoc configurations for Docusaurus (#2411)
- Fix docstrings to avoid errors in API reference generation (#2423)

### 🌀 Miscellaneous

- Add MCPTool/MCPToolset warm_up (#2384)

## [integrations/mcp-v0.0.8] - 2025-10-14

### 🐛 Bug Fixes

- Surface MCPToolNotFoundError (#2380)

### 📚 Documentation

- Recommend Streamable HTTP instead of SSE (#2338)

### 🧹 Chores

- Add Agent pipeline with MCPToolset deserialization test (#2357)

## [integrations/mcp-v0.7.0] - 2025-09-23

### 🐛 Bug Fixes

- Temporarily disable brave search mcp integration test (#2187)
- Fix mcp types + add py.typed (#2248)
- Make MCPInvocationError compatible with haystack-ai>=2.18.0 (#2297)


### 🧹 Chores

- Standardize readmes - part 2 (#2205)


## [integrations/mcp-v0.5.0] - 2025-08-04

### 🐛 Bug Fixes

- Prevent MCPToolset GC during toolset add (#2019)
- ClientSession expires after idle periods causing ClosedResourceError with empty error message (#2115)

### 🧹 Chores

- Update mcp-haystack integration README.md (#1835)
- Fix linting for ruff 0.12.0 (#1969)
- Remove black (#1985)


## [integrations/mcp-v0.4.0] - 2025-06-11

### 🚀 Features

- Add Secret support to MCPTool and MCPToolset (#1900)

### 🐛 Bug Fixes

- [**breaking**] Use model_dump_json for tool results instead of returning mcp-sdk types.CallToolResult (#1917)


### 🧹 Chores

- Align core-integrations Hatch scripts (#1898)

## [integrations/mcp-v0.3.1] - 2025-05-28

### 🌀 Miscellaneous

- App pins for MCP (#1845)

## [integrations/mcp-v0.3.0] - 2025-05-27

### 🚀 Features

- MCPTool and MCPToolset async resource management improvements (#1758)
- Add streamable-http transport MCP support (#1777)


## [integrations/mcp-v0.2.0] - 2025-05-06

### 🚀 Features

- [**breaking**] Deprecate SSEServerInfo base_url in favour of url (#1662)

### 📚 Documentation

- Add_mcptoolset_docs (#1668)

## [integrations/mcp-v0.1.0] - 2025-04-22

### 🚀 Features

- Add MCPToolset (#1626)


## [integrations/mcp-v0.0.2] - 2025-04-11

### 📚 Documentation

- Fix MCPTool import in code example (#1578)

### ⚙️ CI

- Review testing workflows (#1541)

### 🌀 Miscellaneous

- Feat: Add AsyncExecutor in MCPTool, ensure MCPTool works in hayhooks (#1643)

## [integrations/mcp-v0.0.1] - 2025-03-12

### 🚀 Features

- Add MCP tooling integration (#1487)

<!-- generated by git-cliff -->
