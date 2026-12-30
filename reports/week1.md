# Week 1 Report: Aditya Shirole (adityashirole2007)

## Setup
- LLM provider and model: Groq, `qwen/qwen3.8-27b`
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Levels completed per task: T0: 1-2-3; T1: 1-2-3; T2: 1-2-3; T3: 1-2-3; T4: 1-2-3; T5: 1-2.

## Task 0: First LLM call

I used the plain, non-RAG baseline to test six DSA questions. These checks showed that a fluent answer is not necessarily a complete or accurate answer.

### Most useful hallucinations and vague answers

| Question | What the model said | What was wrong or incomplete | Correct answer |
|---|---|---|---|
| What is the time complexity of binary search? | `O(log n)`. It also said that unsorted data must first be sorted, which would give `O(n log n)` for a single search. | Sorting is not needed for binary search, and a linear search may be the more appropriate choice for unsorted data. The answer also omitted the `O(1)` best case. | Binary search is `O(log n)` in the worst case on sorted, random-access data. For a single search in unsorted data, linear search is `O(n)`. |
| What is the difference between a stack and a queue? | A stack is LIFO and a queue is FIFO. | The basic distinction was correct, but the description of queue insertion and removal was incomplete: a queue normally adds at the rear and removes from the front. | A stack inserts and removes from the same end. A queue inserts at the rear and removes from the front. |
| Can Dijkstra's algorithm handle negative edges if there are no negative cycles? | It answered "no", then gave several examples and called them counterexamples. | The first three examples were actually consistent with Dijkstra's result, so they did not demonstrate a failure. The fourth example was cut off before a complete explanation. | Dijkstra's algorithm assumes non-negative edge weights. A negative edge can cause it to settle a vertex too early. For example, with `A→C = 1`, `A→B = 4`, `B→C = -5`, and `C→D = 1`, Dijkstra may return `D = 2` instead of the true value `0`. Source: [CP-Algorithms](https://cp-algorithms.com/graph/dijkstra.html). |
| Does DSU with only path compression run in `O(alpha(n))` per operation? | It answered "no" and claimed `O(log n)` amortized time, with a citation to Sarnak and Tarjan (1984). | The attribution was incorrect; the relevant result is Tarjan and van Leeuwen. The answer also mixed amortized and worst-case costs and described an invalid union example in which a leaf became a root. | With path compression alone, `m` operations take `O(m log n)`, giving `O(log n)` amortized time. A single operation may still take `O(n)`. Source: [MIT 6.046 recitation notes](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/d25d9d3ba96321326601c8fdd073e60_MIT6_046JS15_Recitation3.pdf). |
| What is Lyndon factorization and how does Duval's algorithm work? | It gave an explanation and pseudocode involving `(j - i) / (k - i + 1)` and `i < j`. | The pseudocode was incorrect. For `"abab"`, integer division could incorrectly produce `a, b, a, b` instead of `ab, ab`. The answer was also cut off and its explanation of Lyndon words was unclear. | Duval's algorithm advances by the period `j - k` and emits Lyndon words using the corrected Duval loop. It runs in linear time and constant auxiliary space. Sources: [CP-Algorithms](https://cp-algorithms.com/string/lyndon_factorization.html) and [Wikipedia](https://en.wikipedia.org/wiki/Monoid_factorisation). |
| What is a sqrt tree and what is its query time? | It reported `O(1)` query time with `O(n log n)` preprocessing and space. | The `O(1)` query result was correct, but the bounds and structure were wrong. The explanation described splitting a whole array into halves with prefixes and suffixes, which is closer to a disjoint sparse table. | A sqrt tree has `O(1)` queries and `O(n log log n)` preprocessing and memory. It recursively creates blocks of size approximately `sqrt(n)` and stores prefix, suffix, and between-block answers. The operation must be associative. Source: [CP-Algorithms](https://cp-algorithms.com/data_structures/sqrt-tree.html). |

### System prompt experiment

I gave the model the same question, "Explain two pointers", but changed only the system message.

| First-year-tutor prompt | Pirate prompt |
|---|---|
| Answered in about five direct sentences. | Used headings, lists, and pirate language throughout. |
| Explained the opposite-ends method. | Covered both opposite-ends and fast/slow patterns. |
| Used a pair-sum example, but no actual numbers. | Stayed in character but included two conceptual slips. |

The pirate response incorrectly described fast/slow pointers as finding the median value of a linked list: they find the middle node, and only have that connection to a median in specific sorted contexts. It also asked "When one loop will do?" which was muddled, since two-pointer solutions often replace nested loops with one loop.

The tutor response partly followed the request for a numbered or short example, but used no actual numbers. A better example would be: in `[1, 3, 4, 6, 9]`, with target `10`, the pointers start at `1` and `9`; because their sum is `10`, the answer is found. For target `7`, `1 + 9` is too large, so moving the right pointer gives `1 + 6 = 7`.

In this experiment, the system prompt clearly controlled tone, length, and structure. It did not guarantee factual correctness or full adherence to every instruction.

### Level 3: implementation and planned measurements

The implementation now supports retries with 5, 10, and 20-second backoff, and it records each call's model, latency, prompt tokens, and completion tokens. I have not yet recorded final average latency, total token usage, or a complete temperature comparison.

Initial temperature observations are that temperature `0` should make repeat runs more consistent, while temperature `1.0` should produce more varied wording and potentially more factual variation. These settings should be compared with several repeated calls before drawing a measured conclusion.

## Task 1: Corpus and chunking

I downloaded the pinned CP-Algorithms corpus, which contains 164 articles. I then implemented fixed-size chunking, heading-based section splitting, small-section merging, and large-section splitting.

| | Fixed-size | Heading-based |
|---|---|---|
| chunks | 1858 | 1124 |
| min / median / max size | 108 / 1000 / 1000 characters | 62 / 1193 / 7061 characters |

The fixed-size baseline was inspected for chunks that cut across code or concepts. Two clear examples were:

1. `graph/dijkstra.md#f7` begins near the end of the Dijkstra complexity explanation and continues into the middle of the C++ implementation. It starts with a few words from the preceding sentence, then reaches code loops and assignments before ending in the middle of the body. This is difficult for search because the opening and ending do not describe a complete idea, and a query for the implementation may match a fragment without enough context.
2. `graph/dijkstra.md#f2` cuts in the middle of a paragraph describing predecessor arrays for shortest-path restoration. Its opening is a continuation of a sentence and its end is also mid-sentence. A search for "restore shortest paths" could receive a technically relevant chunk, but not enough context to explain why the predecessor array works.

For heading-based chunking, I treated `Practice Problems`, `Problems`, `Other Sources`, `References`, and `Related Articles` as noise headings. Their sections and nested sub-sections were excluded because they are mainly links rather than explanatory DSA knowledge.

The main design decision was to use a 300-character minimum and a 2500-character maximum. The minimum prevents one-line or very short sections from becoming weak standalone search units, while the maximum prevents long implementation sections from burying useful text. Oversized code blocks are kept as whole blocks even if they individually exceed the limit.

## Task 2: BM25

I implemented the three BM25 pieces: tokenization and overlap scoring, BM25 fitting and scoring, and an inverted-index NumPy version for faster searches.

### Worked BM25 example

For the three-document example, `negative` and `weights` both occur in two of three documents:

```text
IDF(negative) = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = 0.470
IDF(weights)  = ln(1 + (3 - 2 + 0.5) / (2 + 0.5)) = 0.470
```

With `k1 = 1.5`, `b = 0.75`, the resulting scores are:

| Document | Score |
|---|---:|
| D1: Dijkstra, shortest, path, non, negative, weights | 0.963 |
| D2: Bellman-Ford, shortest, path, negative, weights, negative, cycles | 1.039 |
| D3: segment, tree, range, sum, query | 0.000 |

The output matches the worked example: D2 wins because it contains `negative` twice, while D3 has no matching query words.

### Real-corpus searches

BM25 worked well for:

1. `fenwick tree prefix sum`: the top five results were all Fenwick-tree sections. Exact shared terms such as `fenwick`, `tree`, and `sum` made the match strong.
2. `topological sort dependencies`: the top result was a strongly-connected-components section, but the topological-sort implementation and introduction sections were also highly relevant. The article title and exact phrase `topological sort` helped this query.
3. `dijkstra shortest path negative edges`: BM25 returned Bellman-Ford, Dijkstra, and D-esopo-Pape as the top results. The exact algorithm and shortest-path terms were useful.

BM25 struggled with:

1. `how do I order tasks so each comes after the ones it depends on`: it returned Knapsack, suffix-array, and binary-search sections rather than topological sorting. The query used natural-language descriptions instead of the exact corpus term `topological`.
2. `can I paint a graph with two colours`: it initially returned tree-painting and edge-coloring results before bipartite graphs. It matched words such as `paint`, `graph`, and `two`, but missed the exact concept `bipartite`.

These failures illustrate a core BM25 limitation: it searches exact words or close variants, not meaning or synonyms.

### Level 3

I replaced the Level 2 document-by-document Python loop with an inverted index and NumPy arrays. On 1124 corpus chunks, a Fenwick query took an average of 5.86 ms with the plain-loop implementation and 0.09 ms with NumPy/inverted-index scoring, roughly a 65-fold improvement. This is a local benchmark rather than an end-to-end benchmark including file loading and result formatting.

I also compared my implementation with `rank-bm25`'s `BM25Okapi` on five queries. The top-five lists usually agreed, but a few rankings differed. `rank-bm25` also provides handling for negative/very-common-word IDF behavior, while the course implementation uses the specified positive logarithmic formula for every term. The larger the corpus and the commoner the term, the more this convention can affect close rankings. I did not tune `k1` or `b` yet because reliable tuning requires the benchmark questions and Recall@k measurements from Task 4.

## Task 3: Embeddings

I implemented dense meaning search using normalized embedding vectors. Each corpus chunk is converted into an embedding and stored as one normalized row. A query is embedded and normalized in the same way, and the most relevant chunks are found with `matrix @ query`.

| Query | BM25 result | Dense/embedding result |
|---|---|---|
| fenwick tree prefix sum | Strong: all top-five results were from the Fenwick-tree article. | To be rerun with a locally available MiniLM model; exact names may still favor BM25. |
| how do I order tasks so each comes after the ones it depends on | Weak: it missed the term `topological` and returned unrelated articles. | Likely to improve because it can recognize the dependency and ordering concept, but this needs the real-model run recorded. |
| can I paint a graph with two colours | Weak: tree-painting and edge-coloring results appeared before the bipartite result. | Likely to recognize `paint` as `colour` and `two-colour graph` as `bipartite`, but this needs the real-model run recorded. |

I also ran the fake encoder test suite for this task rather than relying only on the real model. Its three-vector exercise confirmed cosine similarity and row normalization, and its DenseRetriever tests confirmed that the query and corpus are compared in the same vector space.

### Level 3

The implementation now caches normalized embedding matrices by hashing the encoder model name, chunk IDs, and chunk index text. Loading a matching `.npy` file avoids re-embedding the corpus on the next run.

Reciprocal Rank Fusion combines BM25 and dense rankings. With the implementation's default `k = 60`, rank 1 contributes `1/61`, rank 2 contributes `1/62`, and later ranks contribute progressively less. Ranks are used instead of raw scores because BM25 and cosine-similarity scores have different ranges and are not directly comparable.

## Task 4: Benchmark and evaluation

I created a natural student-style benchmark file with 10 questions across graphs, data structures, dynamic programming, strings, and searching. The file passed `benchmark/validate.py` with no errors or warnings.

### BM25 results

| Question set | recall@1 | recall@3 | recall@5 | recall@10 | mrr |
|---|---:|---:|---:|---:|---:|
| All 20 questions | 0.31 | 0.59 | 0.65 | 0.79 | 0.58 |
| My 10 questions | 0.23 | 0.57 | 0.65 | 0.80 | 0.52 |

The full per-question output is available in `outputs/retrieval_eval.json`. Dense and hybrid comparison values are still pending because the real embedding model could not be downloaded within the available run time.

### Five failures analyzed

1. **Friendship groups:** The question described friendships and merging people, but never used the corpus terms `union`, `representative`, or `disjoint set`. BM25 returned connected-components and geometry articles. This is a synonym/wording failure; dense search or a query-expansion step could help.

2. **Negative route penalties:** The question mentioned a greedy route settling too early. BM25 found Bellman-Ford but not Dijkstra within the top gold coverage, and also returned minimum-cost-flow and Floyd-Warshall. This shows that a broad shortest-path query can match several similar articles while the first exact gold context is still missing.

3. **Sorted-score boundaries:** The question described a cutoff and finding values "not smaller" or "larger". It did not use `binary search`, `lower bound`, or `upper bound`, so BM25 returned DSU, segment trees, and Bellman-Ford. This is another no-keyword failure.

4. **All-pairs city routes:** The question did not name Floyd-Warshall and used the general phrases `every pair` and `shortest route`. BM25 selected BFS and minimum spanning tree results. The failure came from a lack of exact algorithm terms and competition from other graph problems.

5. **Mentor negative-edge question:** BM25 found Bellman-Ford immediately, but Dijkstra was not inside the top few chunks reported. This is a gold-list/multi-document ranking issue: a conceptually relevant article appeared, but every gold article did not appear in the first five chunks.

### Level 3

I implemented `reciprocal_rank` so MRR can be included in the evaluation summary. I have not yet run the chunking, k1/b, embedding-model, or hybrid experiments because they require the remaining benchmark and real dense-model runs.

## Task 5: RAG with citations

I implemented citation parsing, source formatting, RAG prompt construction, citation validation, and the plain-LLM/RAG pipeline.

### Level 1

`extract_citations()` finds `[S1]`, `[ s3 ]`, and `[S10]` patterns in answer text. It preserves citation order and removes repeated source numbers.

### Level 2

`format_sources()` gives each retrieved chunk a source number and a label containing the article path and section. `build_messages()` adds those sources to the system-and-user prompt and places the student's question after them. `check_citations()` reports:

- cited source numbers
- source numbers outside the valid range
- whether the answer contains any citation
- whether the answer explicitly says it could not find the information

I ran a live BM25 RAG smoke test for "why does Dijkstra fail with negative edges?" The answer correctly stayed close to the sources, stated that Dijkstra requires non-negative weights, mentioned Bellman-Ford, and refused when the retrieved text did not explain the mechanism. It also marked valid cited chunks and did not invent a source number.

The live plain-LLM smoke test could not complete because this Windows console could not encode one Unicode infinity symbol in the terminal output. This was an output-encoding issue, not a task-level test failure.

### Level 3

The refusal behavior is implemented through the exact `I couldn't find this in my notes.` instruction and the `said_not_found` checker. I started the full 10-question plus 2-unanswerable comparison, but stopped the provider run after it remained active for several minutes. It did not produce `outputs/baseline_vs_rag.md`, so I have not recorded a measured refusal rate or completed citation-faithfulness sampling yet.

The three reported verdict examples, refusal count, faithfulness count, and prompt experiments remain to be filled after a complete comparison run.

## Reflection
- The most surprising thing this week: a confident and well-written explanation can contain a significant factual error.
- What still feels fuzzy: how to distinguish an implementation problem from a limitation of the model during debugging.
- 3 questions for my mentor:
  1. What is the best way to verify a niche DSA answer when sources disagree or are outdated?
  2. How much exact code correctness should I require from a small model answer?
  3. What information should be logged for later cost and latency comparisons?
