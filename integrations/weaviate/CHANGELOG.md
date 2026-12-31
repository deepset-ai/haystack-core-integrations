# Changelog

## [integrations/weaviate-v8.2.3] - 2026-12-30

### 🐛 Bug Fixes

- Weaviate - keep timezone offsets in date filters and returned documents (#4600)


## [integrations/weaviate-v8.2.2] - 2026-12-18

### 🐛 Bug Fixes

- *(weaviate)* Return all unique values in metadata methods (#4498)


## [integrations/weaviate-v8.2.1] - 2026-12-17

### 🐛 Bug Fixes

- *(weaviate)* Ask for a vector index when creating a collection without vector settings (#4471)

### 📚 Documentation

- Document content filter semantics in full-text document stores (#4301)

### 🧹 Chores

- Configure Ruff namespace packages to avoid PLW0406 (#4452)


## [integrations/weaviate-v8.2.0] - 2026-11-11

### 🐛 Bug Fixes

- Weaviate - keep documents without the field when negating range filters (#4224)


## [integrations/weaviate-v8.1.0] - 2026-11-11

### 🚀 Features

- WeaviateDocumentStore - add grpc_host for a separate gRPC endpoint (#3972)


## [integrations/weaviate-v8.0.1] - 2026-11-04

### 🐛 Bug Fixes

- *(weaviate)* Drop multivector_embedding when writing documents (#4192)

### 🧹 Chores

- Bump Weaviate test server to 1.39.13 (#4144)


## [integrations/weaviate-v8.0.0] - 2026-10-16

### 🐛 Bug Fixes

- Honor explicit zero distance/certainty, raise FilterError for unknown operators, and use Weaviate's native NOT for negating contains operator (#3957)

### 🧪 Testing

- Cover Weaviate filters, retriever components and pipeline serde (#3958)
- Run Weaviate serde and conversion tests in the unit job (#3955)

### 🧹 Chores

- Alias datetime imports as dt for ruff 0.17 ICN001 (#4088)
- [**breaking**] Drop Python 3.10 support (#4105)


## [integrations/weaviate-v7.9.0] - 2026-09-21

### 🚀 Features

- Send X-Weaviate-Client-Integration telemetry header (#3954)

### ⚙️ CI

- Improve changelog generation; fix existing changelogs (#3883)

### 🧹 Chores

- Raise weaviate-client floor and test against Weaviate 1.39 (#3956)


## [integrations/weaviate-v7.8.0] - 2026-09-01

### 🐛 Bug Fixes

- `Weaviate` match `search_term` against metadata field value, not content + default size value set to 10 (#3643)
- Fix new issues raised by ruff 0.16.0 (#3670)
- `WeaviateDocumentStore` get_metadata_field_unique_values setting list of values to return to `Any` (#3708)
- Weaviate adding optional parameter `filters` to `get_metadata_field_unique_values()` (#3741)
- Standardize license files (#3771)

### 🧪 Testing

- `WeaviateDocumentStore` removing duplicated tests already covered by haystack Mixin tests (#3787)


## [integrations/weaviate-v7.7.0] - 2026-07-22

### 🚜 Refactor

- Align Weaviate closing methods to standard (#3630)


## [integrations/weaviate-v7.6.0] - 2026-06-22

### 🐛 Bug Fixes

- Serialize WeaviateDocumentStore grpc_port and grpc_secure (#3453)

### 🧹 Chores

- Weaviate - lower-bound pin for python-dateutil (#3270)


## [integrations/weaviate-v7.5.0] - 2026-04-27

### 🐛 Bug Fixes

- Remove document mutation from weaviate tests(#3160)

### 🚜 Refactor

- Weaviate, chroma, elasticsearch, opensearch, azure_ai_search use `_normalize_metadata_field_name` from haystack.utils (#2953)

### 🧪 Testing

- Test compatible integrations with python 3.14; update pyproject (#3001)
- Track test coverage for all integrations (#3065)
- Weaviate - add unit tests (#3169)

### 🧹 Chores

- Add ANN type annotations to stackit, togetherai, unstructured, valkey, watsonx, weave, weaviate (#2994)
- Enforce ruff docstring rules (D102/D103/D205/D209/D213/D417/D419) in integrations 41-47 (#3012)

### 🌀 Miscellaneous

- `WeaviateDocumentStore` rely on Mixin tests (#3005)
- !refactor: use async mixin tests in `WeaviateDocumentStore` + fix bug in write_documents (#3225)

## [integrations/weaviate-v7.4.0] - 2026-03-17

### 🐛 Bug Fixes

- Weaviate - stop ignoring _split_overlap meta field (#2966)


## [integrations/weaviate-v7.3.0] - 2026-03-11

### 🚀 Features

- Add missing async methods for `WeaviateDocumentStore` (#2929)


## [integrations/weaviate-v7.2.0] - 2026-03-06

### 🐛 Bug Fixes

- Remove unnecessary connection test and add `close`/`close_async` methods to `WeaviateDocumentStore` (#2891)

### 📚 Documentation

- Simplify pydoc configs (#2855)

### 🧪 Testing

- Replacing each `DocumentStore` specific tests and used the generalised ones from `haystack.testing.document_store` (#2812)
- Fix Weaviate tests to include grpc_config (#2871)


## [integrations/weaviate-v7.1.0] - 2026-01-29

### 🚀 Features

- Adding count with filtering operations to `WeaviateDocumentStore` (#2767)


## [integrations/weaviate-v7.0.0] - 2026-01-13

### 🐛 Bug Fixes

- `WeaviateDocumentStore `_to_document()` and `to_data_object()` should be static methods (#2669)

### 🧹 Chores

- Make fmt command more forgiving (#2671)
- [**breaking**] Weaviate - drop Python 3.9 and use X|Y typing (#2733)


## [integrations/weaviate-v6.5.0] - 2026-01-08

### 🚀 Features

- Adding `delete_by_filter` and `update_by_filter` to `WeaviateDocumentStore` (#2656)


## [integrations/weaviate-v6.4.0] - 2025-12-16

### 🚀 Features

- Add `run_async` to all Weaviate retrievers (#2607)

### 📚 Documentation

- Add pydoc configurations for Docusaurus (#2411)

### ⚙️ CI

- Change pytest command (#2475)

### 🧹 Chores

- Remove Readme API CI workflow and configs (#2573)

### 🌀 Miscellaneous

- Enhancement: Adopt PEP 585 type hinting (part 5) (#2528)

## [integrations/weaviate-v6.3.0] - 2025-10-03

### 🚀 Features

- Implement `delete_all_documents` for weaviate integration (#2354)


### 🌀 Miscellaneous

- Fix: Update version of weaviate in docker-compose file (#2347)

## [integrations/weaviate-v6.2.0] - 2025-09-18

### 🚀 Features

- Weaviate Hybrid Retrieval (#2276)

### 🧹 Chores

- Remove black (#1985)
- Standardize readmes - part 2 (#2205)


## [integrations/weaviate-v6.1.0] - 2025-06-20

### 🐛 Bug Fixes

- Weaviate - fix types + add py.typed (#1977)


### ⚙️ CI

- Review testing workflows (#1541)

### 🧹 Chores

- Align core-integrations Hatch scripts (#1898)
- Update md files for new hatch scripts (#1911)

## [integrations/weaviate-v6.0.0] - 2025-03-11


### 🧹 Chores

- Remove Python 3.8 support (#1421)
- Weaviate - pin haystack and remove dataframe checks (#1521)

### 🌀 Miscellaneous

- Docs: Update document store descriptions for deepset Pipeline Builder (#1447)

## [integrations/weaviate-v5.0.0] - 2025-02-17

### 🧹 Chores

- Fix linting/isort (#1215)
- Inherit from `FilterDocumentsTestWithDataframe` in Document Stores (#1290)
- [**breaking**] Weaviate - remove dataframe support (#1406)


## [integrations/weaviate-v4.0.2] - 2024-11-13

### 🐛 Bug Fixes

- Dependency for weaviate document store (#1186)


## [integrations/weaviate-v4.0.1] - 2024-11-11

### 🌀 Miscellaneous

- Fix: Weaviate - skip `_split_overlap` meta field (#1173)

## [integrations/weaviate-v4.0.0] - 2024-10-18

### 🐛 Bug Fixes

- Compatibility with Weaviate 4.9.0 (#1143)

### ⚙️ CI

- Adopt uv as installer (#1142)

### 🧹 Chores

- Update changelog after removing legacy filters (#1083)
- Update ruff linting scripts and settings (#1105)

## [integrations/weaviate-v3.0.0] - 2024-09-12

### 🧹 Chores

- Weaviate - remove legacy filter support (#1070)


## [integrations/weaviate-v2.2.1] - 2024-09-07

### 🐛 Bug Fixes

- Pin weaviate-client (#1046)
- Weaviate - fix connection issues with some WCS URLs (#1058)

### 🧪 Testing

- Do not retry tests in `hatch run test` command (#954)

### 🌀 Miscellaneous

- Chore: weaviate - ruff update, don't ruff tests (#986)

## [integrations/weaviate-v2.2.0] - 2024-08-02

### 🌀 Miscellaneous

- Fix: Weaviate: Use collections.list_all instead of collections._get_all (#921)

## [integrations/weaviate-v2.1.3] - 2024-07-17

### 🌀 Miscellaneous

- Fix: `weaviate` - Fallback to default filter policy when deserializing retrievers without the init parameter  (#903)

## [integrations/weaviate-v2.1.2] - 2024-07-15

### 🚀 Features

- Add filter_policy to weaviate integration (#824)

### 🧹 Chores

- Update ruff invocation to include check parameter (#853)

### 🌀 Miscellaneous

- Chore: Minor retriever pydoc fix (#884)

## [integrations/weaviate-v2.1.1] - 2024-06-25

### 🐛 Bug Fixes

- Weaviate filter error (#811)
- Fix connection to Weaviate Cloud Service (#624)

### ⚙️ CI

- Retry tests to reduce flakyness (#836)

### 🌀 Miscellaneous

- Handle connection to WCS and add tests
- Revert "Handle connection to WCS and add tests"
- Ci: install `pytest-rerunfailures` where needed; add retry config to `test-cov` script (#845)

## [integrations/weaviate-v2.1.0] - 2024-06-10

### 🚀 Features

- Defer the database connection to when it's needed (#802)

### 🐛 Bug Fixes

- Weaviate schema class name conversion which preserves PascalCase (#707)

### 🌀 Miscellaneous

- Chore: add license classifiers (#680)
- Chore: change the pydoc renderer class (#718)

## [integrations/weaviate-v2.0.0] - 2024-03-25

### 📚 Documentation

- Disable-class-def (#556)
- Fix docstrings (#586)

### 🌀 Miscellaneous

- Make tests show coverage (#566)
- Migrate from weaviate python client v3  to v4 (#463)
- Refactor tests (#574)
- Remove references to Python 3.7 (#601)
- Make Document Stores initially skip `SparseEmbedding` (#606)
- Fix Weaviate retrievers returning no score (#621)
- Update Weaviate docstrings (#622)

## [integrations/weaviate-v1.0.2] - 2024-02-27

### 🐛 Bug Fixes

- Fix order of API docs (#447)
- Weaviate: fix auth tests (#488)

### 📚 Documentation

- Update category slug (#442)

### 🌀 Miscellaneous

- Make retrievers return dicts (#491)

## [integrations/weaviate-v1.0.0] - 2024-02-15

### 🚀 Features

- Generate weaviate API docs (#351)

### 🌀 Miscellaneous

- WeaviateDocumentStore initialization and serialization (#187)
- Move package under haystack_integrations (#214)
- Add `collection_name` parameter and creation (#215)
- Support more collection settings when creating a new `WeaviateDocumentStore` (#260)
- Implement `count_document` for WeaviateDocumentStore (#267)
- Add methods to convert from Document to Weaviate data object and viceversa (#269)
- Add filter, write and delete documents in Weaviate (#270)
- Implement filtering for `WeaviateDocumentStore` (#278)
- Add `WeaviateBM25Retriever` (#410)
- Add `WeaviateEmbeddingRetriever` (#412)
- Update Weaviate docs configs (#414)
- Update WeaviateDocumentStore authentication to use new Secret class (#425)

## [integrations/weaviate-v0.0.0] - 2024-01-10

### 🌀 Miscellaneous

- Setup everything to start working on the Weaviate integration (#186)

<!-- generated by git-cliff -->
