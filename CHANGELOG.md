## Changelog 🔄
All notable changes to the Massive Legal Embedding Benchmark (MLEB) will be documented here. This project adheres to [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html). A new major version means scores are not comparable with the previous major version's, because datasets were added, removed, or replaced, or because the evaluation method changed. A new minor version means models were added, removed, or renamed.

## [3.0.0] - Unreleased
### Added
- Added the LEXam dataset, bringing MLEB to 13 datasets.
- Added Kanon 2.5 Embedder.
- Added Dinghy Law 8B v1.

### Changed
- Upgraded `mteb` to 2.27.18 and `transformers` to 5, and re-evaluated every model on every dataset. `mteb` 2 no longer adds a space to the start of each document, so scores differ slightly from version 2's.
- Pinned Legal RAG Bench to revision `f84b769`, because the previously pinned revision no longer exists.

### Fixed
- Fixed Gemini Embedding 001's queries being embedded as documents, caused by a bug in the version of `langchain-google-genai` used for versions 1 and 2. Its scores rose by about 4 points on average.

### Removed
- Removed Jina Embeddings v4 and Snowflake Arctic Embed M v2.0, which cannot run under `transformers` 5.
- Removed the `xformers` dependency, which no model needs.

## [2.2.0] - 2026-02-24
### Changed
- Renamed Gemini Embedding to Gemini Embedding 001.

### Removed
- Removed Voyage 3 Large, Voyage 3.5, Voyage 3.5 Lite, and Voyage Law 2.

## [2.1.0] - 2026-02-21
### Added
- Added Jina Embeddings v5 Text Small and Jina Embeddings v5 Text Nano.

## [2.0.0] - 2026-02-20
### Added
- Added the Legal RAG Bench and ECHR Retrieval datasets, bringing MLEB to 12 datasets.
- Added Voyage 4, Voyage 4 Large, and Voyage 4 Lite.

## [1.1.0] - 2025-11-07
### Added
- Added Free Law ModernBERT Base.

## [1.0.0] - 2025-10-15
### Added
- Initial release, with 10 datasets and 21 models.

[3.0.0]: https://github.com/isaacus-dev/mleb/compare/v2.2.0...v3.0.0
[2.2.0]: https://github.com/isaacus-dev/mleb/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/isaacus-dev/mleb/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/isaacus-dev/mleb/compare/v1.1.0...v2.0.0
[1.1.0]: https://github.com/isaacus-dev/mleb/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/isaacus-dev/mleb/releases/tag/v1.0.0
