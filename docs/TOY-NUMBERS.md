# Shared toy examples

Lessons reuse the same toy data so a learner recognises it from lesson to lesson.
Use these exact values where a lesson needs them. Recompute anything derived with
`node` (or in lesson.js from these inputs) — never type a derived number by hand.

## ML Foundations (01-foundations)

- Vectors: `a = [2, 1]`, `b = [1, 3]` → `a·b = 5`, `|a| = √5`, `|b| = √10`.
- Matrices: `A = [[1,2,3],[4,5,6]]` (2×3), `B = [[1,0],[0,1],[2,1]]` (3×2) → `AB = [[7,5],[16,11]]` (2×2).
- Neuron / training examples: a tiny network that takes 2 inputs. Lessons 03–06 should
  share one example: inputs `x = [1.0, 2.0]`, weights `w = [0.5, -0.25]`, bias `b = 0.1`,
  target `y = 1` (binary) — so `z = 0.1`. Lesson 06 (backprop) continues from lesson 05's numbers.

## Large Language Models (02-llm)

- Vocabulary (8 tokens, id → token): `0 <eos>, 1 the, 2 cat, 3 sat, 4 on, 5 mat, 6 dog, 7 ran`.
- Running sentence: **"the cat sat on the" → next token "mat"**. Ids `[1, 2, 3, 4, 1]`, target `5`.
- `d_model = 4`. Embedding matrix `E` (8×4), row = token id:
  ```
  0 <eos> [0.0, 0.0, 0.0, 0.0]
  1 the   [0.2, 0.1, 0.0, 0.3]
  2 cat   [0.9, 0.1, 0.8, 0.2]
  3 sat   [0.1, 0.9, 0.2, 0.7]
  4 on    [0.3, 0.2, 0.1, 0.6]
  5 mat   [0.8, 0.0, 0.9, 0.1]
  6 dog   [0.9, 0.2, 0.7, 0.3]
  7 ran   [0.1, 0.8, 0.3, 0.8]
  ```
  (cat, dog and mat are close; sat and ran are close.)
- Toy positional vectors for positions 0,1,2: `[0.0,0.1,0.0,0.1]`, `[0.1,0.0,0.1,0.0]`, `[0.0,-0.1,0.0,-0.1]`.
- Attention lessons use the first 3 tokens "the cat sat": `X = E[ids] + P` (3×4)
  ```
  X  = [[0.2,0.2,0.0,0.4],[1.0,0.1,0.9,0.2],[0.1,0.8,0.2,0.6]]
  Wq = [[1,0],[0,1],[1,0],[0,1]]   Wk = [[0,1],[1,0],[1,0],[0,1]]   Wv = [[1,0],[0,1],[0.5,0.5],[0,1]]   (4×2, d_k = 2)
  Q  = [[0.2,0.6],[1.9,0.3],[0.3,1.4]]
  K  = [[0.2,0.6],[1.0,1.2],[1.0,0.7]]
  V  = [[0.2,0.6],[1.45,0.75],[0.2,1.5]]
  QKᵀ      = [[0.40,0.92,0.62],[0.56,2.26,2.11],[0.90,1.98,1.28]]
  QKᵀ/√2   = [[0.2828,0.6505,0.4384],[0.3960,1.5981,1.4920],[0.6364,1.4001,0.9051]]
  softmax  = [[0.2768,0.3998,0.3234],[0.1366,0.4546,0.4088],[0.2245,0.4818,0.2937]]
  output   = [[0.6998,0.9510],[0.7682,1.0361],[0.8023,0.9366]]
  causal softmax = [[1,0,0],[0.2311,0.7689,0],[0.2245,0.4818,0.2937]]
  causal output  = [[0.2,0.6],[1.1611,0.7153],[0.8023,0.9366]]
  ```
- Final-position logits over the 8-token vocab (generation & sampling lesson, and the
  "what is an LLM" overview): `[-1.0, 0.5, 0.2, -0.3, 0.1, 2.1, 1.2, -0.5]`
  - T=1   → `[0.0214,0.0960,0.0711,0.0431,0.0643,0.4754,0.1933,0.0353]` ("mat" 47.5%, "dog" 19.3%)
  - T=0.5 → `[0.0016,0.0323,0.0177,0.0065,0.0145,0.7921,0.1309,0.0044]`
  - T=2   → `[0.0585,0.1239,0.1066,0.0830,0.1014,0.2757,0.1758,0.0751]`

## RAG (03-rag)

- Corpus: **"Acme Corp Employee Handbook"** (`handbook.pdf`, 3 pages) plus `it-policy.md`.
- Running question: **"How many vacation days do new employees get?"**
- Answer chunk (teal, the one that should be retrieved): *"New employees receive 20 days of
  paid vacation per year, accrued monthly."* Distractors: sick leave (10 days), public holidays,
  remote-work policy, laptop policy, expense policy.
- Toy 3-d embeddings may be invented per lesson, but the vacation chunk must be the top hit,
  with the sick-leave chunk second.

## Agentic AI (04-agentic-ai)

- Running task: **"Should I take an umbrella in Paris tomorrow?"** (weather) and, for multi-step
  lessons, **"Book a table for 2 near the Louvre tomorrow at 7pm if it won't rain."**
- Tools: `get_weather(city, date)` → `{"city":"Paris","date":"tomorrow","rain_prob":0.8,"temp_c":14}`,
  `search_restaurants(near, party_size, time)`, `book_table(restaurant_id, time, party_size)`,
  `calculator(expression)`.
