# Changelog

## [integrations/qdrant-v15.0.2] - 2026-12-30

### 🐛 Bug Fixes

- Align Qdrant document count annotations with native filter support (#4596)


## [integrations/qdrant-v15.0.1] - 2026-12-08

### 🐛 Bug Fixes

- Respect zero top_k in the Qdrant dense, sparse and hybrid retrievers (#4349)


## [integrations/qdrant-v15.0.0] - 2026-12-08

### 🐛 Bug Fixes

- Qdrant - scale l2 and sparse scores by the metric actually used (#4411)


## [integrations/qdrant-v14.0.2] - 2026-12-08

### 🐛 Bug Fixes

- Qdrant - match no documents for an empty `in` filter (#4346)


## [integrations/qdrant-v14.0.1] - 2026-12-04

### 🐛 Bug Fixes

- Qdrant - warn when an in-memory store mixes sync and async clients (#4347)


## [integrations/qdrant-v14.0.0] - 2026-11-25

### 🚀 Features

- [**breaking**] Qdrant - add prefetch_limit to hybrid retrieval (#4295)

### 🐛 Bug Fixes

- *(qdrant)* Accept the meta. prefix in count_unique_metadata_by_filter (#4250)


## [integrations/qdrant-v13.2.0] - 2026-11-11

### 🚀 Features

- Qdrant - add multivector support (#4231)


## [integrations/qdrant-v13.1.1] - 2026-11-09

### 🐛 Bug Fixes

- Qdrant - apply scale_score to grouped results and fix write progress bar (#4171)
- Include unindexed fields in Qdrant get_metadata_fields_info (#4178)
- Qdrant - match numeric filter values with a closed range (#4161)

## [integrations/qdrant-v13.1.0] - 2026-10-22

### 🚀 Features

- Add ability to specify qdrant client kwargs (#4048)


## [integrations/qdrant-v13.0.0] - 2026-10-16

### 🧪 Testing

- Test compatible integrations with Python 3.15; update pyproject (#4104)

### 🧹 Chores

- [**breaking**] Drop Python 3.10 support (#4105)


## [integrations/qdrant-v12.0.0] - 2026-10-09

### 🐛 Bug Fixes

- [**breaking**] Use exact matching for Qdrant equality and membership filters (#3950)

### 🧹 Chores

- Drop redundant deserialize_secrets_inplace calls in integrations requiring haystack-ai>=2.23 (#4058)


## [integrations/qdrant-v11.1.0] - 2026-10-01

### 🐛 Bug Fixes

- *(qdrant)* Respect falsy run() overrides in retrievers (#4007)

### 📚 Documentation

- Clarify score_threshold semantics for Qdrant hybrid retrieval (#4008)


## [integrations/qdrant-v11.0.0] - 2026-09-25

### 🚜 Refactor

- [**breaking**] Qdrant - propagate errors on backend failures instead of empty responses (#3997)

### ⚙️ CI

- Improve changelog generation; fix existing changelogs (#3883)


## [integrations/qdrant-v10.6.0] - 2026-09-01

### 🐛 Bug Fixes

- Standardize license files (#3771)
- `QdrantDocumentStore` removing duplicated tests already covered by haystack Mixin tests + fixing dedup + adding missing Async test (#3785)


## [integrations/qdrant-v10.5.0] - 2026-08-03

### 🚀 Features

- *(qdrant)* Expose RRF k and weights parameters in QdrantHybridRetriever (#3702)

### 🐛 Bug Fixes

- `Qdrant` normalisation of .meta usage in `get_metadata_field_unique_values()` (#3642)
- `Qdrant` adding offset based pagination to `get_metadata_field_unique_values()` (#3697)


## [integrations/qdrant-v10.4.0] - 2026-07-27

### 🚀 Features

- Add closing methods for Qdrant (#3671)

### 🐛 Bug Fixes

- Fix new issues raised by ruff 0.16.0 (#3670)


## [integrations/qdrant-v10.3.1] - 2026-07-06

### 🐛 Bug Fixes

- Replace in-place dataclass mutations in document stores (#3114)

### 📚 Documentation

- Replace old haystack core imports with haystack_integrations paths (#3545)

### 🧪 Testing

- Track test coverage for all integrations (#3065)
- Mark some tests as integration in Faiss and Qdrant (#3076)
- Qdrant - add unit tests (#3183)
- Qdrant - add more unit tests (#3221)
- *(qdrant)* Use async DocumentStore mixin tests (#3093)

### 🧹 Chores

- Enforce ruff docstring rules in integrations 31-40 (openrouter, opensearch, optimum, paddleocr, pgvector, pinecone, pyversity, qdrant, ragas, snowflake) (#3011)


## [integrations/qdrant-v10.3.0] - 2026-03-23

### 📚 Documentation

- Simplify pydoc configs (#2855)

### 🧪 Testing

- Replacing each `DocumentStore` specific tests and used the generalised ones from `haystack.testing.document_store` (#2812)
- Test compatible integrations with python 3.14; update pyproject (#3001)

### 🧹 Chores

- Standardize author mentions (#2897)
- Add ANN ruff ruleset to optimum, paddleocr, pgvector, pinecone, pyversity, qdrant, ragas, snowflake (#2992)

### 🌀 Miscellaneous

- !test: `QdrantDocumentStore` use Mixin tests +  updated signature `get_metadata_fields_info(self) -> dict[str, dict[str, str]]`: (#3004)

## [integrations/qdrant-v10.2.1] - 2026-02-02

### 📚 Documentation

- Fixing `QdrantDocumentStore` docstring parsing error (#2806)


## [integrations/qdrant-v10.2.0] - 2026-02-02

### 🌀 Miscellaneous

- Feat: `QdrantDocumentStore` return number deleted docs on `delete_by_filter` (#2807)

## [integrations/qdrant-v10.1.0] - 2026-02-02

### 🚀 Features

- Adding count with filtering operations to`QdrantDocumentStore` (#2803)

### 🧹 Chores

- Disabling progress bar in `QdrantDocumentStore` tests (#2797)


## [integrations/qdrant-v10.0.0] - 2026-01-13

### 🧹 Chores

- Make fmt command more forgiving (#2671)
- [**breaking**] Qdrant - drop Python 3.9 and use X|Y typing (#2726)


## [integrations/qdrant-v9.5.0] - 2026-01-07

### 🚀 Features

- Adding `delete_by_filter()` and `update_by_filter()` to `QdrantDocumentStore` (#2650)

### 🐛 Bug Fixes

- Fix types for qdrant-client 1.16.1 (#2561)

### 🧹 Chores

- Remove Readme API CI workflow and configs (#2573)


## [integrations/qdrant-v9.4.0] - 2025-11-18

### 🧹 Chores

- [**breaking**] Qdrant - remove `init_from` init parameter for compatibility with `qdrant-client==1.16.0` (#2531)

### 🌀 Miscellaneous

- Enhancement: Adopt PEP 585 type hinting (part 5) (#2528)

## [integrations/qdrant-v9.3.0] - 2025-11-11

### 🚀 Features

- Adding `delete_all_docs` to Qdrant document store (#2363)

### 📚 Documentation

- Add pydoc configurations for Docusaurus (#2411)

### ⚙️ CI

- Change pytest command (#2475)

### 🧹 Chores

- Remove black (#1985)
- Standardize readmes - part 2 (#2205)


## [integrations/qdrant-v9.2.0] - 2025-06-12

### 🐛 Bug Fixes

- Fix Qdrant types + add py.typed (#1919)


### 🧹 Chores

- Align core-integrations Hatch scripts (#1898)
- Update md files for new hatch scripts (#1911)

## [integrations/qdrant-v9.1.3] - 2025-05-28

### 🌀 Miscellaneous

- Add pins for Qdrant (#1853)

## [integrations/qdrant-v9.1.2] - 2025-05-27

### 🐛 Bug Fixes

- Fix exposing Qdrant api-key in `metadata` field when running `to_dict` (#1813)


## [integrations/qdrant-v9.1.1] - 2025-03-20


### ⚙️ CI

- Review testing workflows (#1541)

### 🌀 Miscellaneous

- Fix: `TypeError` in `QdrantDocumentStore` when handling duplicate documents (#1551)

## [integrations/qdrant-v9.1.0] - 2025-03-14

### 🚀 Features

- Qdrant -- async support (#1480)


## [integrations/qdrant-v9.0.0] - 2025-03-11


### 🧹 Chores

- Use Haystack logging across integrations (#1484)
- Qdrant - pin haystack and remove dataframe checks (#1519)

## [integrations/qdrant-v8.1.0] - 2025-03-07

### 🧹 Chores

- Remove Python 3.8 support (#1421)

### 🌀 Miscellaneous

- Docs: Update document store descriptions for deepset Pipeline Builder (#1447)
- Refactor: Qdrant - raise error if existing collection is not compatible with Haystack (#1481)

## [integrations/qdrant-v8.0.0] - 2025-02-19

### 🧹 Chores

- Fix linting/isort (#1215)
- Inherit from `FilterDocumentsTestWithDataframe` in Document Stores (#1290)
- [**breaking**] Qdrant - remove dataframe support (#1403)


## [integrations/qdrant-v7.0.0] - 2024-10-29

### ⚙️ CI

- Adopt uv as installer (#1142)

### 🧹 Chores

- Update ruff linting scripts and settings (#1105)

### 🌀 Miscellaneous

- Refactor!: Qdrant - remove `index` parameter from methods (#1160)

## [integrations/qdrant-v6.0.0] - 2024-09-13

### 🌀 Miscellaneous

- Remove support for deprecated legacy filters in Qdrant (#1084)

## [integrations/qdrant-v5.1.0] - 2024-09-12

### 🚀 Features

- Qdrant - Add group_by and group_size optional parameters to Retrievers (#1054)


## [integrations/qdrant-v5.0.0] - 2024-09-02

### 🌀 Miscellaneous

- Fix!: fix type errors in `QdrantDocumentStore`; rename `ids` (parameter of `delete_documents`) to `document_ids` (#1041)

## [integrations/qdrant-v4.2.0] - 2024-08-27

### 🚜 Refactor

- Qdrant Query API (#1025)

### 🧪 Testing

- Do not retry tests in `hatch run test` command (#954)

### 🌀 Miscellaneous

- Chore: Update Qdrant tests for the new `apply_filter_policy` usage (#969)
- Chore: qdrant - ruff update, don't ruff tests (#989)

## [integrations/qdrant-v4.1.2] - 2024-07-15

### 🐛 Bug Fixes

- `qdrant` - Fallback to default filter policy when deserializing retrievers without the init parameter (#902)


## [integrations/qdrant-v4.1.1] - 2024-07-10

### 🚀 Features

- Add filter_policy to qdrant integration (#819)

### 🐛 Bug Fixes

- Errors in convert_filters_to_qdrant (#870)

### 🌀 Miscellaneous

- Chore: Minor retriever pydoc fix (#884)

## [integrations/qdrant-v4.1.0] - 2024-07-03

### 🚀 Features

- Add `score_threshold` to Qdrant Retrievers (#860)
- Qdrant - add support for BM42 (#864)


## [integrations/qdrant-v4.0.0] - 2024-07-02

### 🚜 Refactor

- [**breaking**] Qdrant - remove unused init parameters: `content_field`, `name_field`, `embedding_field`, and `duplicate_documents` (#861)
- [**breaking**] Qdrant - set `scale_score` default value to `False` (#862)

### ⚙️ CI

- Retry tests to reduce flakyness (#836)

### 🧹 Chores

- Update ruff invocation to include check parameter (#853)

### 🌀 Miscellaneous

- Ci: install `pytest-rerunfailures` where needed; add retry config to `test-cov` script (#845)

## [integrations/qdrant-v3.8.1] - 2024-06-20

### 📚 Documentation

- Added docstrings for QdrantDocumentStore (#808)


## [integrations/qdrant-v3.8.0] - 2024-06-06

### 🚀 Features

- Add force_disable_check_same_thread init param for Qdrant local client (#779)

## [integrations/qdrant-v3.7.0] - 2024-05-24

### 🚀 Features

- Make get_distance and recreate_collection public, replace deprecated recreate_collection function (#754)

## [integrations/qdrant-v3.6.0] - 2024-05-24

### 🚀 Features

- Defer database connection to the first usage (#748)

### 🌀 Miscellaneous

- Qdrant - improve docstrings for retrievers (#687)
- Chore: change the pydoc renderer class (#718)
- Allow vanilla qdrant filters (#692)

## [integrations/qdrant-v3.5.0] - 2024-04-24

### 🌀 Miscellaneous

- Chore: add license classifiers (#680)
- Qdrant - add hybrid retriever (#675)

## [integrations/qdrant-v3.4.0] - 2024-04-23

### 🌀 Miscellaneous

- Add embedding retrieval example (#666)
- Rename `QdrantSparseRetriever` to `QdrantSparseEmbeddingRetriever` (#681)

## [integrations/qdrant-v3.3.1] - 2024-04-12

### 🌀 Miscellaneous

- Add migration utility function for Sparse Embedding support (#659)

## [integrations/qdrant-v3.3.0] - 2024-04-12

### 🚀 Features

- *(Qdrant)* Start to work on sparse vector integration (#578)

## [integrations/qdrant-v3.2.1] - 2024-04-09

### 🐛 Bug Fixes

- Fix `haystack-ai` pins (#649)

## [integrations/qdrant-v3.2.0] - 2024-03-27

### 🚀 Features

- *(Qdrant)* Allow payload indexing + on disk vectors (#553)
- Qdrant datetime filtering support (#570)

### 📚 Documentation

- Disable-class-def (#556)

### 🌀 Miscellaneous

- Make tests show coverage (#566)
- Remove references to Python 3.7 (#601)
- Make Document Stores initially skip `SparseEmbedding` (#606)

## [integrations/qdrant-v3.1.0] - 2024-03-06

### 🐛 Bug Fixes

- Fix: fix linter errors (#282)
- Fix order of API docs (#447)
- Doc: fixing docstrings for qdrant (#518)

### 🚜 Refactor

- [**breaking**] Qdrant - update secret management (#405)

### 📚 Documentation

- Update category slug (#442)
- Small consistency improvements (#536)

### ⚙️ CI

- Generate API docs for Qdrant (#361)

## [integrations/qdrant-v3.0.0] - 2024-01-22

### 🌀 Miscellaneous

- [**breaking**] Change import paths (#255)

## [integrations/qdrant-v2.0.1] - 2024-01-18

### 🐛 Bug Fixes

- Fix import paths for beta5 (#237)

### 🌀 Miscellaneous

- Renamed QdrntRetriever to QdrntEmbeddingRetriever (#174)

## [integrations/qdrant-v2.0.0] - 2023-12-18

### 🚀 Features

- Add Qdrant integration (#98)

### 🚜 Refactor

- Use `hatch_vcs` to manage integrations versioning (#103)

<!-- generated by git-cliff -->
