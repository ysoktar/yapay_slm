# yapay_slm

Data engineering, preprocessing, tokenization, and pretraining pipeline for a custom Small Language Model (SLM) built from a local 1 TB SSD corpus (`D:\datasets`), including **FineWiki** (all 325 Wikipedia languages), **Common Pile Stack Exchange**, and local curated documents.

---

## Repository Contents

| File | Purpose |
|---|---|
| `download_datasets.py` | Resumable, zero-`C:\`-cache downloader for `HuggingFaceFW/finewiki` (Parquet) and `common-pile/stackexchange_filtered` (stream-converted to Zstd Parquet on `D:\datasets`). |
| `verify_datasets.py` | Verifies exact byte size + Hugging Face LFS SHA-256 for all 404 FineWiki Parquet files, and runs full row-group decompression + document-count verification across all 44 Stack Exchange Parquet shards. |

### Local Storage Layout (`D:\datasets`)

> **Note:** Keep all caches, temporary files, and training shards on `D:\` (never `C:\`).

- `D:\datasets\finewiki\data\<lang>\*.parquet` — 404 Parquet shards (~184.7 GiB / 198.4 GB, 325 languages, August 2025 Wikimedia Enterprise HTML extraction)
- `D:\datasets\stackexchange_filtered\stackexchange-dolma-*.parquet` — 44 Zstd Parquet shards (~31.1 GiB, ~30.99M Q&A documents)
- `D:\datasets\checksums.sha256` — Verified SHA-256 manifest for all 448 shards
- Additional local corpus files on `D:\` (books, PDFs, language materials)

### Quick Commands

```powershell
# 1. Download / resume datasets to D:\datasets (optional: set $env:HF_TOKEN="hf_...")
python download_datasets.py

# 2. Verify SHA-256 hashes & Parquet integrity (add --delete-corrupt to auto-remove any bad shard)
python verify_datasets.py
```

---

## Phase 1: First Pre-Processing Pipeline

All preprocessing should run **streaming shard-by-shard** (e.g., `pyarrow.parquet.ParquetFile.iter_batches`) so peak RAM stays well below 16 GB and disk usage stays under control on `D:\`.

### 1.1 Schema Unification & Disk Space Reclamation
Convert every source into a single canonical Parquet schema before filtering/deduping:
- Columns: `doc_id` (string), `text` (string), `source` (string: `finewiki`, `stackexchange`, `books`, etc.), `language` (string ISO code), `title` (string, nullable), `url` (string, nullable).
- **Important for FineWiki:** Each raw FineWiki shard includes 14 columns including raw `wikitext` and `infoboxes`. Reading only `["text", "id", "title", "in_language", "url"]` during preprocessing and writing out the cleaned Parquet shards will reclaim roughly **~50% of FineWiki's disk footprint** (~90 GB).
- **For local PDFs / books on `D:\`:** Extract clean reading-order text (`pymupdf` / `pdfplumber` / OCR only where needed), fix broken end-of-line hyphenation (`exam-\nple` → `example`), and strip repeating headers, footers, and standalone page numbers.

### 1.2 Unicode & Whitespace Normalization
Run lightweight, lossless text normalization on every document:
1. Normalize Unicode to **NFC** (`unicodedata.normalize("NFC", text)`).
2. Replace non-breaking spaces (`\xa0`, common in FineWiki) and exotic whitespace with standard spaces (`" "`).
3. Strip zero-width and control characters (`\u200b`, `\ufeff`, `\x00`–`\x08`, etc.) while keeping `\n` and `\t` (tabs/indentation are essential for Stack Exchange code blocks).
4. Normalize line endings (`\r\n` / `\r` → `\n`) and collapse 3+ consecutive blank lines into `\n\n`.

### 1.3 Quality & Heuristic Filtering
FineWiki and Common Pile Stack Exchange are already cleanly extracted, but pretraining quality improves significantly with lightweight heuristic filters (inspired by FineWeb / Gopher / C4):
- **Minimum length (stub removal):**
  - Drop ultra-short Wikipedia stubs (e.g., `< 300` characters or `< 50` words) — many year/species articles are 1-sentence stubs.
  - Drop empty or near-empty Stack Exchange posts (`< 150` characters).
- **Bot-wiki & language selection:**
  - Decide your target language set and weights early. For example, Cebuano (`ceb`) contains 5.6M mostly bot-generated stubs vs. Turkish (`tr`) with 630k human-written articles. Either restrict to your target languages or aggressively filter/downsample bot-heavy editions.
  - Verify document language on unlabelled sources (PDFs/web files) with a fast classifier (`fasttext` LID-176 or `GlotLID`).
- **Low-prose & boilerplate filtering:**
  - Filter pages with excessively high bullet-line ratio (raw index/list pages), very low alphabetic character ratio (except code-heavy Stack Exchange posts), or excessive repeated lines/n-grams.
  - Keep code-aware thresholds separate for `stackexchange` so code snippets, symbols, and indented blocks are **not** penalized by prose heuristics.
- **Optional hygiene:**
  - Basic PII redaction (emails, phone numbers, raw IP addresses) on non-encyclopedic sources.
  - Benchmark decontamination (n-gram check against eval sets like MMLU, GSM8K, HellaSwag, ARC) if you plan to report clean benchmark scores.

### 1.4 Deduplication
Duplicate text causes memorization and wastes compute:
1. **Exact deduplication:** Compute a 64-bit hash (e.g., `xxhash64`) of normalized documents (and optionally paragraphs/lines across web/book sources) and keep one copy.
2. **Near-deduplication (MinHash + LSH):** Group documents by language/domain and deduplicate near-identical documents (e.g., 5-gram or 13-gram shingles, 128 permutations, Jaccard similarity ≥ 0.8) using streaming/bucketed tools (`datatrove`, `text-dedup`, or disk-backed LSH).

### 1.5 Train / Validation Split & Domain Mixing
- **Deterministic document-level split:** Hash each surviving `doc_id` to assign ~**99.5% train / 0.5% validation** stratified by `(source, language)` so validation covers every domain and language without leakage.
- **Domain & language weighting:** Define explicit sampling weights (e.g., upsampling high-signal Stack Exchange Q&A, textbooks, and target languages like English/Turkish/German/Spanish relative to giant encyclopedic subsets) either before packing or dynamically in the dataloader.

---

## Phase 2: Tokenizer Training & Corpus Tokenization

### 2.1 Tokenizer Architecture & Design Choices
- **Algorithm:** **Byte-level BPE** (via Hugging Face `tokenizers` or `sentencepiece` with `byte_fallback=True`). Byte-level BPE guarantees zero `<unk>` tokens across all 325 languages, code, and math symbols.
- **Vocabulary size:**
  - Single-language / bilingual SLM: **32,768** (`uint16` friendly)
  - Multilingual + code SLM: **49,152 – 65,536** (still fits in `uint16` — half the disk/RAM I/O of `uint32`!)
  - Always pick a multiple of **64 or 128** for GPU Tensor Core efficiency.
- **Pre-tokenization rules:**
  - Split digits into individual digits (or 1–3 digit chunks) so arithmetic and numbers generalize cleanly.
  - Preserve whitespace/indentation (critical for Python/C/SQL code in Stack Exchange).
  - Do **not** lowercase (case carries meaning in code, acronyms, German nouns, and proper names).
- **Reserve special tokens upfront** (so you never resize embeddings later during SFT):
  ```text
  <|bos|>, <|eos|>, <|pad|>, <|system|>, <|user|>, <|assistant|>, <|code|>, <|reserved_0|> .. <|reserved_15|>
  ```

### 2.2 Building a Stratified Tokenizer Training Sample
Do **not** train BPE on the entire 200+ GB corpus — it wastes RAM and over-represents the largest language:
- Sample **2 GB – 10 GB** of cleaned text across all target languages and domains (fits comfortably in 16 GB RAM).
- Use **temperature sampling** across languages: $p_i \propto n_i^{\alpha}$ with $\alpha \in [0.3, 0.5]$, plus a strong slice of Stack Exchange code/Q&A and books. This prevents non-English languages (e.g., Turkish, German, Spanish) from getting split into tiny character fragments.

### 2.3 Evaluating the Tokenizer Before Tokenizing the Full Corpus
Before committing hours to tokenizing the entire SSD, verify on held-out samples per language & domain:
1. **Fertility (tokens per word):** Target ~1.2–1.5 for English and ~1.4–2.0 for morphologically rich languages like Turkish.
2. **Compression ratio (bytes per token):** Higher is better (~3.5–4.5 bytes/token for prose).
3. **Lossless round-trip test:** Assert `decode(encode(s)) == s` on UTF-8 text, Turkish diacritics (`ğ, ş, ı, İ, ö, ü, ç`), German umlauts, LaTeX math, and multi-line indented code.

### 2.4 Streaming Tokenization & Binary Shard Packing
Once the tokenizer passes evaluation:
1. **Stream cleaned Parquet shards** in batches using multiprocessing (`tokenizers` is Rust-backed and fast across all CPU cores).
2. **Document boundaries:** Append `<|eos|>` to the end of every document (and optionally prepend `<|bos|>`).
3. **Shuffle at the document level** (e.g., across buckets/shards) so consecutive training batches mix Wikipedia, Stack Exchange, and books evenly.
4. **Pack into flat memory-mapped binary shards** (`.bin` / `.npy` via `numpy.memmap`, ~50M–100M tokens per shard, stored under `D:\datasets\tokenized\train\` and `val\`):
   - Use **`uint16`** when `vocab_size <= 65,535` (2 bytes/token → 10B tokens = ~20 GB on disk).
   - Use **`uint32`** if `vocab_size > 65,535`.
   - Write a small `manifest.json` recording tokenizer SHA-256, vocab size, dtype, shard list, and exact token counts per split.
5. **Pre-training sanity check:** Decode 5–10 random slices from the packed `.bin` shards and confirm clean `<|eos|>` separation, valid UTF-8, and expected domain/language proportions before launching model training.
   - *(Training tip: if using FlashAttention / FlexAttention, pass document-boundary attention masks at `<|eos|>` tokens so cross-document attention does not leak context between unrelated articles.)*

---

## Next Steps Checklist

- [x] Download `common-pile/stackexchange_filtered` (44 shards) & convert to Zstd Parquet on `D:\datasets`
- [x] Download `HuggingFaceFW/finewiki` (404 shards, all 325 languages) to `D:\datasets`
- [ ] Verify SHA-256 hashes & Parquet integrity across all 448 shards (`verify_datasets.py`)
- [ ] Build `preprocess.py` (streaming cleaning, stub/heuristic filtering, language selection, deduplication)
- [ ] Build `train_tokenizer.py` (stratified sample + Byte-level BPE training + fertility evaluation)
- [ ] Build `tokenize_corpus.py` (parallel streaming tokenization into packed `uint16` `.bin` shards)
