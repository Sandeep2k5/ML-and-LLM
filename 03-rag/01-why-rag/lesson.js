/* 03-rag / 01 — Why RAG?
   One question ("How many vacation days do new employees get?") asked of an LLM
   twice: once from memory (wrong), once with the Acme handbook retrieved into the
   prompt (right). Then the full pipeline, and RAG against fine-tuning and long context. */

(function () {
  'use strict';

  var S = LV.S;

  /* ---------------- the toy data, shared with the rest of the RAG section ---------------- */
  var QUESTION = 'How many vacation days do new employees get?';
  var Q_VEC = [0.7, 0.7, 0.1];   /* toy 3-d embedding of the question */

  /* chunks in the order they sit in the corpus; vec = invented 3-d embedding */
  var CHUNKS = [
    { id: 'remote', src: 'handbook.pdf · p.3', text: 'Staff may work remotely up to 2 days per week with manager approval.', vec: [0.3, 0.0, 0.5] },
    { id: 'hol',    src: 'handbook.pdf · p.2', text: 'The office is closed on 11 public holidays each year.', vec: [0.6, 0.0, 0.4] },
    { id: 'vac',    src: 'handbook.pdf · p.2', text: 'New employees receive 20 days of paid vacation per year, accrued monthly.', vec: [0.85, 0.5, 0.05] },
    { id: 'sick',   src: 'handbook.pdf · p.2', text: 'Employees get 10 days of paid sick leave per year.', vec: [0.8, 0.25, 0.1] },
    { id: 'exp',    src: 'handbook.pdf · p.3', text: 'Expenses over $50 need a receipt and manager sign-off.', vec: [0.1, 0.05, 0.3] },
    { id: 'laptop', src: 'it-policy.md',       text: 'Every employee is issued a laptop on their first day.', vec: [0.05, 0.0, 0.95] }
  ];
  function cos(a, b) {
    var d = 0, na = 0, nb = 0;
    for (var i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return d / Math.sqrt(na * nb);
  }
  CHUNKS.forEach(function (c) { c.score = cos(Q_VEC, c.vec); });
  var RANKED = CHUNKS.slice().sort(function (a, b) { return b.score - a.score; });
  var RANK = {}; RANKED.forEach(function (c, i) { RANK[c.id] = i; });
  var TOPK = 2;
  var TOP = RANKED.slice(0, TOPK);          /* vac, sick */
  function byId(id) { for (var i = 0; i < CHUNKS.length; i++) if (CHUNKS[i].id === id) return CHUNKS[i]; }

  /* token arithmetic for the long-context comparison */
  var TOK_PER_PAGE = 500, CHUNK_TOK = 200, OVERHEAD_TOK = 100, WINDOW = 1000000, PRICE_PER_M = 4;
  var RAG_TOK = TOPK * CHUNK_TOK + OVERHEAD_TOK;   /* 500 */
  function fmtInt(n) { return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
  function usd(t) { var v = t * PRICE_PER_M / 1e6; return v < 0.01 ? '$' + v.toFixed(4) : (v < 10 ? '$' + v.toFixed(2) : '$' + fmtInt(v)); }

  /* ---------------- small helpers ---------------- */
  function title(t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y) {
    return S.text({ key: 'n', x: 500, y: y || 500, anchor: 'top', w: 860, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function qBox(o) {
    var p = { key: 'q', x: 140, y: 270, anchor: 'center', w: 210, h: 84, tone: 'accent', size: 14, bold: true,
      text: '"How many vacation days\ndo new employees get?"', label: 'new hire asks' };
    for (var k in o) p[k] = o[k];
    return S.box(p);
  }
  function llm(o) {
    var p = { key: 'llm', x: 500, y: 270, anchor: 'center', w: 170, h: 96, tone: 'purple', size: 22, bold: true, text: 'LLM', sub: 'weights frozen at training time' };
    for (var k in o) p[k] = o[k];
    return S.box(p);
  }
  function ans(text, tone, o) {
    var p = { key: 'ans', x: 845, y: 270, anchor: 'center', w: 250, h: 110, tone: tone, size: 14, text: text, label: 'answer' };
    for (var k in o) p[k] = o[k];
    return S.box(p);
  }
  var WRONG = '"New employees typically\nget 15 days of paid\nvacation per year."';
  var RIGHT = '"New employees get 20 days\nof paid vacation per year,\naccrued monthly."\n[handbook.pdf, p.2]';

  function chunkBox(c, x, y, w, o) {
    var p = { key: 'ch-' + c.id, x: x, y: y, w: w, h: 50, tone: 'teal', size: 13, text: c.text };
    for (var k in o) p[k] = o[k];
    return S.box(p);
  }

  /* pipeline geometry (chapter 4) */
  var IDX_Y = 165, QRY_Y = 395;
  var IDX = [
    { k: 'p-docs',  x: 110, t: 'handbook.pdf\nit-policy.md', tone: 'teal',   sub: '' },
    { k: 'p-load',  x: 290, t: 'Load',  tone: 'neutral', sub: 'lesson 2' },
    { k: 'p-chunk', x: 470, t: 'Chunk', tone: 'neutral', sub: 'lesson 2' },
    { k: 'p-embed', x: 650, t: 'Embed', tone: 'purple',  sub: 'lesson 3' },
    { k: 'p-store', x: 860, t: 'Vector\nstore', tone: 'teal', sub: 'lesson 4' }
  ];
  var QRY = [
    { k: 'p-q',     x: 100, t: 'question', tone: 'accent', sub: '' },
    { k: 'p-qemb',  x: 250, t: 'Embed', tone: 'purple', sub: 'lesson 3' },
    { k: 'p-search',x: 400, t: 'Search\ntop-k', tone: 'teal', sub: 'lessons 4, 6' },
    { k: 'p-prompt',x: 555, t: 'Build\nprompt', tone: 'neutral', sub: 'lesson 5' },
    { k: 'p-llm',   x: 710, t: 'LLM', tone: 'purple', sub: 'lesson 5' },
    { k: 'p-ans',   x: 870, t: 'answer +\ncitation', tone: 'green', sub: 'lesson 7' }
  ];
  function pipeline(focus, extra) {
    /* focus: null | 'idx' | 'qry' */
    extra = extra || {};
    var out = [
      S.region({ key: 'r-idx', x: 30, y: 82, w: 940, h: 175, title: 'INDEXING — offline, whenever documents change', tone: 'teal', dim: focus === 'qry' }),
      S.region({ key: 'r-qry', x: 30, y: 312, w: 940, h: 175, title: 'QUERYING — online, on every question', tone: 'accent', dim: focus === 'idx' })
    ];
    IDX.forEach(function (b, i) {
      out.push(S.box({ key: b.k, x: b.x, y: IDX_Y, anchor: 'center', w: b.k === 'p-docs' ? 130 : 110, h: 64, text: b.t, tone: (extra.tone && extra.tone[b.k]) || b.tone, bold: true, size: b.k === 'p-docs' ? 12.5 : 15, sub: b.sub, dim: focus === 'qry', glow: extra.glow === b.k, pulse: extra.pulse === b.k }));
      if (i) out.push(S.arrow({ key: 'pa-i' + i, from: IDX[i - 1].k, to: b.k, tone: 'teal', flow: focus === 'idx' || extra.flowIdx, dim: focus === 'qry' }));
    });
    QRY.forEach(function (b, i) {
      out.push(S.box({ key: b.k, x: b.x, y: QRY_Y, anchor: 'center', w: 104, h: 64, text: b.t, tone: (extra.tone && extra.tone[b.k]) || b.tone, bold: true, size: 14, sub: b.sub, dim: focus === 'idx', glow: extra.glow === b.k }));
      if (i) out.push(S.arrow({ key: 'pa-q' + i, from: QRY[i - 1].k, to: b.k, tone: 'accent', flow: focus === 'qry', dim: focus === 'idx' }));
    });
    out.push(S.arrow({ key: 'pa-link', points: [[860, 234], [860, 300], [400, 300], 'p-search@top'], tone: 'teal', dashed: true, label: 'search reads the store', labelDy: -12, dim: !!focus && focus !== 'qry' }));
    return out;
  }

  /* comparison columns (chapter 5) */
  var COLS = [
    { k: 'ft',  x: 180, t: 'Fine-tune', icon: 'change the weights', tone: 'purple' },
    { k: 'lc',  x: 500, t: 'Long context', icon: 'paste everything in', tone: 'orange' },
    { k: 'rag', x: 820, t: 'RAG', icon: 'paste only what is relevant', tone: 'teal' }
  ];
  function columns(focus) {
    return COLS.map(function (c) {
      return S.box({ key: 'col-' + c.k, x: c.x, y: 110, anchor: 'top', w: 260, h: 70, tone: c.tone, bold: true, size: 17,
        text: c.t + '\n' + c.icon, dim: focus && focus !== c.k, glow: focus === c.k });
    });
  }

  LV.create({
    glossary: {
      'rag': 'Retrieval-Augmented Generation: before the LLM answers, search your own documents for the passages relevant to the question and paste them into the prompt, so the answer is based on them.',
      'retrieval': 'Searching a collection of documents for the passages most relevant to a query.',
      'knowledge cutoff': 'The date after which no data went into a model\'s training set. The model knows nothing that happened, or was written, after it.',
      'hallucination': 'A fluent, confident answer that is not supported by any source — the model produced plausible text instead of true text.',
      'parametric knowledge': 'What a model "knows" because it is stored in its weights (parameters) during training — as opposed to what is in the prompt.',
      'context window': 'The maximum number of tokens a model can read in one request: instructions, documents, conversation and question together.',
      'chunk': 'A short passage — usually a few sentences to a few paragraphs — cut from a longer document so it can be searched and quoted on its own.',
      'top-k': 'Keep only the k highest-scoring results of a search. With k = 2, the two best chunks go into the prompt.',
      'embedding': 'A list of numbers that represents the meaning of a piece of text, so that similar meanings get similar numbers.',
      'grounded': 'An answer is grounded when every claim in it can be traced back to a passage the model was given.',
      'fine-tuning': 'Continuing to train an existing model on your own examples, which changes its weights.',
      'citation': 'A pointer from a sentence in the answer back to the document (and page) it came from, so a human can check it.'
    },

    steps: [
      /* ======================= 1. The question ======================= */
      {
        chapter: 'The question',
        title: 'A new hire asks a simple question',
        text: '<p>Meet our running example for the whole RAG section. A new employee at <b>Acme Corp</b> types a question into the company chatbot:</p>' +
          '<p><span class="c-accent">"How many vacation days do new employees get?"</span></p>' +
          '<p>The question is the <span class="c-accent">input</span> (blue). It goes to an <span class="c-purple">LLM</span> (purple) — the same kind of model you built up piece by piece in the LLM section: tokens in, one next token out, repeated.</p>' +
          '<p>The true answer is in a 3-page PDF, the <i>Acme Corp Employee Handbook</i>. The model has never seen that PDF. Watch what happens.</p>',
        scene: function () {
          return [
            title('One question, one model'),
            qBox(),
            llm(),
            S.arrow({ key: 'a-q', from: 'q', to: 'llm', tone: 'accent', flow: true, width: 2.5 }),
            note('Nothing else is connected to the model. Whatever it says next must come from what it learned during training.')
          ];
        }
      },
      {
        chapter: 'The question',
        title: 'It answers — confidently',
        text: '<p>The model replies with a smooth, friendly sentence: <span class="c-orange">"New employees typically get 15 days of paid vacation per year."</span></p>' +
          '<p>Nothing about this answer looks wrong. It is grammatical, it is on topic, and 15 days is a perfectly common number for a company to give.</p>' +
          '<p>The answer box is <span class="c-orange">orange</span> because it is what we are looking at right now — we have not checked it yet.</p>',
        scene: function () {
          return [
            title('The model answers from memory'),
            qBox(),
            llm({ glow: true }),
            S.arrow({ key: 'a-q', from: 'q', to: 'llm', tone: 'accent', width: 2.5 }),
            ans(WRONG, 'orange'),
            S.arrow({ key: 'a-ans', from: 'llm', to: 'ans', tone: 'orange', flow: true, width: 2.5 }),
            note('The model was not told it might not know. It simply wrote the most plausible-sounding continuation of the question.')
          ];
        }
      },
      {
        chapter: 'The question',
        title: 'The handbook says 20',
        text: '<p>Now open the handbook. Page 2 says: <span class="c-teal">"New employees receive 20 days of paid vacation per year, accrued monthly."</span></p>' +
          '<p>The model was off by five days, and it gave no hint of doubt. A fluent, confident answer that no source supports is called a <span class="term">hallucination</span>.</p>' +
          '<div class="note warn">A hallucination is not the model "lying" or "malfunctioning". It is doing exactly what it was trained to do — produce likely text. Likely and true are different things, and the model has no internal signal that tells them apart.</div>',
        scene: function () {
          return [
            title('Plausible is not the same as true', 'red'),
            qBox({ dim: true }),
            llm({ dim: true }),
            S.arrow({ key: 'a-q', from: 'q', to: 'llm', tone: 'accent', dim: true }),
            ans(WRONG, 'red', { label: 'answer — wrong' }),
            S.arrow({ key: 'a-ans', from: 'llm', to: 'ans', tone: 'red', dim: true }),
            S.doc({ key: 'hb', x: 330, y: 380, w: 120, h: 112, icon: '📄', title: 'handbook.pdf', lines: 5, tone: 'teal', sub: 'page 2 of 3' }),
            S.box({ key: 'truth', x: 480, y: 392, w: 260, h: 90, tone: 'teal', size: 13.5, text: '"New employees receive 20 days of paid vacation per year, accrued monthly."', label: 'what the handbook actually says' }),
            S.token({ key: 'neq', x: 845, y: 400, anchor: 'top', text: '15 ≠ 20', tone: 'red', size: 18, bold: true, pulse: true }),
            S.arrow({ key: 'a-x', from: 'truth@right', to: 'neq@left', tone: 'red', dashed: true }),
            note('Same question, same model — and the true answer was sitting in a file the company already had.', 528)
          ];
        }
      },
      {
        chapter: 'The question',
        title: 'Why it said 15: it is predicting, not looking up',
        text: '<p>Remember how generation works (LLM section, <i>Generation &amp; Sampling</i>): at each position the model outputs a probability for every possible next token.</p>' +
          '<p>After <code>"…new employees get"</code>, the next token is a number. The model has read thousands of handbooks from <i>other</i> companies, so it spreads its probability over the numbers companies usually give. The bars here are illustrative, but the shape is the point: <b>15</b> is the most common number on the internet, so it wins.</p>' +
          '<p>Nothing in this distribution is about <i>Acme</i>. The model has no way to know which company you mean, so it answers for the average company.</p>',
        scene: function () {
          return [
            title('The next token is a guess from a distribution'),
            S.box({ key: 'ctx', x: 40, y: 140, w: 360, h: 70, tone: 'accent', mono: true, size: 14, text: '"…how many vacation days\n do new employees get? They get"', label: 'text so far' }),
            llm({ x: 220, y: 330, w: 150, h: 80, sub: 'learned from public text' }),
            S.arrow({ key: 'a-q', from: 'ctx', to: 'llm', tone: 'accent' }),
            S.bars({ key: 'nb', x: 520, y: 120, w: 420, h: 280, values: [0.20, 0.38, 0.17, 0.15, 0.10], labels: ['10', '15', '20', '25', '30'], max: 0.5, tone: 'orange', hl: 1, digits: 2, label: 'P(next token) — illustrative' }),
            S.arrow({ key: 'a-ans', from: 'llm', to: 'nb', tone: 'orange' }),
            note('"20" — the true answer for Acme — only gets 17%. The model is not wrong about the world in general; it simply has no information about this company.')
          ];
        }
      },

      /* ======================= 2. Three gaps ======================= */
      {
        chapter: 'Three gaps',
        title: 'Everything the model knows is baked into its weights',
        text: '<p>Where does an LLM\'s knowledge live? In its <span class="c-purple">weights</span> — the billions of numbers set during training (LLM section, <i>Training an LLM</i>).</p>' +
          '<p>Training reads a huge pile of text once, and squeezes patterns from it into the weights. After that the weights are <b>frozen</b>. Knowledge stored this way is called <span class="term">parametric knowledge</span>.</p>' +
          '<p>That single fact causes all three problems in this chapter.</p>',
        scene: function () {
          var docs = [['web', 'web pages'], ['books', 'books'], ['code', 'code'], ['wiki', 'encyclopedias']];
          var out = [title('Training writes knowledge into the weights, once')];
          docs.forEach(function (d, i) {
            out.push(S.doc({ key: 'td-' + d[0], x: 50 + (i % 2) * 130, y: 110 + Math.floor(i / 2) * 170, w: 110, h: 120, icon: '📄', title: d[1], lines: 5, tone: 'neutral' }));
          });
          out.push(S.region({ key: 'r-train', x: 30, y: 90, w: 280, h: 370, title: 'training data (public)', tone: 'neutral' }));
          out.push(llm({ x: 600, y: 260, w: 200, h: 110, text: 'LLM\nweights', size: 20, sub: 'frozen after training' }));
          out.push(S.arrow({ key: 'a-train', from: 'r-train', to: 'llm', tone: 'purple', flow: true, width: 3, label: 'training', labelDy: -14 }));
          out.push(S.box({ key: 'lock', x: 860, y: 260, anchor: 'center', w: 150, h: 70, tone: 'muted', text: 'no new facts\nafter this point', size: 13.5 }));
          out.push(S.arrow({ key: 'a-lock', from: 'llm', to: 'lock', tone: 'muted', dashed: true, head: false }));
          out.push(note('To change what the model "knows", you would have to change the weights — that is, train it again.'));
          return out;
        }
      },
      {
        chapter: 'Three gaps',
        title: 'Gap 1 — the knowledge cutoff',
        text: '<p>Training data is collected up to some date and then stops. That date is the model\'s <span class="term">knowledge cutoff</span>.</p>' +
          '<p>Follow the timeline. The data stops; months later the model ships; months after that Acme <span class="c-orange">changes its vacation policy</span> from 15 to 20 days; and you ask your question even later. The model can only know the old world.</p>' +
          '<p>Even if Acme\'s handbook had been public, the model would quote the <i>old</i> number — with the same confidence.</p>',
        scene: function () {
          var marks = [
            { k: 'tm0', x: 120, t: 'training data\ncollected', tone: 'purple' },
            { k: 'tm1', x: 340, t: 'knowledge\ncutoff', tone: 'red' },
            { k: 'tm2', x: 520, t: '+6 months:\nmodel ships', tone: 'purple' },
            { k: 'tm3', x: 700, t: '+9 months: Acme\nupdates handbook', tone: 'orange' },
            { k: 'tm4', x: 880, t: '+18 months:\nyou ask', tone: 'accent' }
          ];
          var out = [
            title('The model\'s world stops at the cutoff'),
            S.box({ key: 'known', x: 60, y: 225, w: 280, h: 14, tone: 'purple', text: '', cls: 'fill', label: 'what the model can know' }),
            S.box({ key: 'unknown', x: 340, y: 225, w: 600, h: 14, tone: 'muted', text: '', label: 'invisible to the model' }),
            S.arrow({ key: 'tl', points: [[40, 300], [960, 300]], tone: 'muted', width: 2 })
          ];
          marks.forEach(function (m) {
            out.push(S.box({ key: m.k + '-dot', x: m.x, y: 300, anchor: 'center', w: 14, h: 14, tone: m.tone, text: '', cls: 'fill' }));
            out.push(S.text({ key: m.k, x: m.x, y: 322, anchor: 'top', text: m.t, size: 13.5, tone: m.tone, cls: 'center', bold: m.k === 'tm1' }));
          });
          out.push(S.box({ key: 'pol-old', x: 160, y: 400, w: 200, h: 46, tone: 'purple', size: 13.5, text: 'old policy: 15 days', sub: 'maybe in training data' }));
          out.push(S.box({ key: 'pol-new', x: 600, y: 400, w: 200, h: 46, tone: 'orange', size: 13.5, text: 'new policy: 20 days', sub: 'never in training data' }));
          out.push(note('A model cannot know anything written after its cutoff — and every model has one.', 515));
          return out;
        }
      },
      {
        chapter: 'Three gaps',
        title: 'Gap 2 — private data was never in training',
        text: '<p>Even with no cutoff problem, the handbook lives on Acme\'s <b>intranet</b>, behind a login. Web crawlers never saw it, so it was never training data.</p>' +
          '<p>The same is true for almost everything a company actually wants to ask about: contracts, support tickets, internal wikis, code, customer records. A general-purpose model knows the public internet; it does not know <i>your</i> organisation.</p>' +
          '<p>The <span class="c-red">red</span> arrow is blocked: there is no path from these files into the model\'s weights.</p>',
        scene: function () {
          return [
            title('Your documents never reached the model'),
            S.region({ key: 'r-pub', x: 40, y: 90, w: 300, h: 200, title: 'public internet', tone: 'neutral' }),
            S.doc({ key: 'td-web', x: 65, y: 135, w: 110, h: 120, icon: '🌐', title: 'web pages', lines: 5, tone: 'neutral' }),
            S.doc({ key: 'td-books', x: 205, y: 135, w: 110, h: 120, icon: '📚', title: 'books', lines: 5, tone: 'neutral' }),
            S.region({ key: 'r-priv', x: 40, y: 320, w: 300, h: 170, title: 'Acme intranet 🔒', tone: 'teal' }),
            S.doc({ key: 'hb', x: 65, y: 352, w: 110, h: 112, icon: '📄', title: 'handbook.pdf', lines: 5, tone: 'teal' }),
            S.doc({ key: 'itp', x: 205, y: 352, w: 110, h: 112, icon: '📝', title: 'it-policy.md', lines: 5, tone: 'teal' }),
            llm({ x: 680, y: 290, w: 200, h: 110, text: 'LLM\nweights', size: 20, sub: 'trained on public text only' }),
            S.arrow({ key: 'a-train', from: 'r-pub@right', to: 'llm@left', tone: 'purple', flow: true, width: 3, label: 'trained on' }),
            S.arrow({ key: 'a-priv', from: 'r-priv@right', to: 'llm@left', tone: 'red', dashed: true, width: 2.5, label: 'never seen', labelDy: 14 }),
            note('No amount of model size fixes this. A bigger model has read more of the public web — but still none of your intranet.', 520)
          ];
        }
      },
      {
        chapter: 'Three gaps',
        title: 'Gap 3 — no sources, so nothing to check',
        text: '<p>Suppose the model happened to say 20. Could the new hire trust it? Not really: the answer arrives with <b>no source</b>.</p>' +
          '<p>Parametric knowledge is smeared across billions of weights. There is no "page 2" inside the model to point at, so it cannot give a <span class="term">citation</span> — and if you ask for one, it may hallucinate that too.</p>' +
          '<p>For an HR question that is annoying. For a legal, medical or financial question it is a deal-breaker: a person must be able to check the answer against the original document.</p>',
        scene: function () {
          return [
            title('An answer you cannot verify'),
            qBox({ dim: true }),
            llm({ dim: true }),
            S.arrow({ key: 'a-q', from: 'q', to: 'llm', tone: 'accent', dim: true }),
            ans(WRONG, 'red', { label: 'answer' }),
            S.arrow({ key: 'a-ans', from: 'llm', to: 'ans', tone: 'red', dim: true }),
            S.token({ key: 'src', x: 845, y: 362, anchor: 'top', text: 'source: ???', tone: 'red', size: 15, pulse: true }),
            note('Without a source, the reader has two choices: trust the model blindly, or go and find the document themselves — in which case, why ask?', 500)
          ];
        }
      },
      {
        chapter: 'Three gaps',
        title: 'Three symptoms, one cause',
        text: '<p>Put the three gaps side by side and they share a root: <b>the only knowledge the model has is what was frozen into its weights</b>.</p>' +
          '<ul><li><span class="c-red">Stale</span> — anything after the cutoff is missing.</li>' +
          '<li><span class="c-red">Blind to private data</span> — anything behind a login is missing.</li>' +
          '<li><span class="c-red">Unverifiable</span> — there is nothing to cite.</li></ul>' +
          '<p>And when the knowledge is missing, the model does not stop — it <span class="term">hallucination</span>s a plausible answer. So the fix is not "a smarter model". The fix is to give the model the facts <i>at the moment it answers</i>.</p>',
        scene: function () {
          return [
            title('Fix the cause, not the symptoms'),
            S.box({ key: 'g1', x: 180, y: 140, anchor: 'center', w: 230, h: 66, tone: 'red', bold: true, size: 15, text: 'stale\n(knowledge cutoff)' }),
            S.box({ key: 'g2', x: 500, y: 140, anchor: 'center', w: 230, h: 66, tone: 'red', bold: true, size: 15, text: 'blind to\nprivate documents' }),
            S.box({ key: 'g3', x: 820, y: 140, anchor: 'center', w: 230, h: 66, tone: 'red', bold: true, size: 15, text: 'unverifiable\n(no citations)' }),
            llm({ x: 500, y: 330, w: 330, h: 90, text: 'knowledge lives only in\nfrozen weights', size: 18, sub: '' }),
            S.arrow({ key: 'a-g1', from: 'llm', to: 'g1', tone: 'red' }),
            S.arrow({ key: 'a-g2', from: 'llm', to: 'g2', tone: 'red' }),
            S.arrow({ key: 'a-g3', from: 'llm', to: 'g3', tone: 'red' }),
            note('…and when knowledge is missing, the model fills the gap with likely-sounding text. That is a hallucination.', 470)
          ];
        }
      },

      /* ======================= 3. The RAG idea ======================= */
      {
        chapter: 'The RAG idea',
        title: 'Closed book versus open book',
        text: '<p>Here is the idea of <span class="term">RAG</span> — <b>Retrieval-Augmented Generation</b> — in one picture.</p>' +
          '<div class="note analogy">A closed-book exam tests what you memorised, and if you did not memorise it you guess. An open-book exam lets you look the answer up first and then write it in your own words, pointing to the page. RAG turns every question into an open-book exam: <b>look it up first, then answer</b>.</div>' +
          '<p>The three words map onto three stages: <span class="c-teal">Retrieval</span> (find the right passages), <b>Augmented</b> (add them to the prompt), <span class="c-green">Generation</span> (the LLM writes the answer from them).</p>',
        scene: function () {
          return [
            title('RAG = an open-book exam for the model'),
            S.region({ key: 'r-closed', x: 40, y: 90, w: 430, h: 330, title: 'closed book — plain LLM', tone: 'red' }),
            S.box({ key: 'cb-q', x: 255, y: 160, anchor: 'center', w: 280, h: 46, tone: 'accent', size: 14, text: 'question' }),
            S.box({ key: 'cb-m', x: 255, y: 255, anchor: 'center', w: 280, h: 46, tone: 'purple', size: 14, text: 'recall from memory (weights)' }),
            S.box({ key: 'cb-a', x: 255, y: 350, anchor: 'center', w: 280, h: 46, tone: 'red', size: 14, text: 'guess if unsure, no source' }),
            S.arrow({ key: 'cb-1', from: 'cb-q', to: 'cb-m', tone: 'muted' }),
            S.arrow({ key: 'cb-2', from: 'cb-m', to: 'cb-a', tone: 'muted' }),
            S.region({ key: 'r-open', x: 530, y: 90, w: 430, h: 330, title: 'open book — RAG', tone: 'green' }),
            S.box({ key: 'ob-q', x: 745, y: 140, anchor: 'center', w: 300, h: 40, tone: 'accent', size: 14, text: 'question' }),
            S.box({ key: 'ob-r', x: 745, y: 210, anchor: 'center', w: 300, h: 40, tone: 'teal', size: 14, bold: true, text: 'R — retrieve relevant passages' }),
            S.box({ key: 'ob-g', x: 745, y: 280, anchor: 'center', w: 300, h: 40, tone: 'neutral', size: 14, bold: true, text: 'A — augment the prompt with them' }),
            S.box({ key: 'ob-a', x: 745, y: 350, anchor: 'center', w: 300, h: 40, tone: 'green', size: 14, bold: true, text: 'G — generate answer + citation' }),
            S.arrow({ key: 'ob-1', from: 'ob-q', to: 'ob-r', tone: 'muted' }),
            S.arrow({ key: 'ob-2', from: 'ob-r', to: 'ob-g', tone: 'muted' }),
            S.arrow({ key: 'ob-3', from: 'ob-g', to: 'ob-a', tone: 'muted' }),
            note('Same model in both columns. RAG does not change the model at all — it changes what the model is given to read.', 470)
          ];
        }
      },
      {
        chapter: 'The RAG idea',
        title: 'R — the documents, cut into chunks',
        text: '<p>Before any question arrives, the handbook and the IT policy are split into short passages called <span class="term">chunk</span>s — here, six of them, one sentence each. (How to cut good chunks is the whole of the next lesson.)</p>' +
          '<p>The chunks are <span class="c-teal">teal</span>: in this course teal always means <i>retrieved data</i> — text that came from your knowledge store, not from the model.</p>' +
          '<p>Why chunks and not whole files? Because we want to hand the model the <b>one sentence</b> that answers the question, not three pages it has to dig through.</p>',
        scene: function () {
          var out = [
            title('Six chunks from Acme\'s documents'),
            qBox({ x: 130, y: 120, w: 210, h: 74, size: 13.5, label: 'question' }),
            S.region({ key: 'kb', x: 290, y: 78, w: 520, h: 410, title: 'knowledge store — 6 chunks', tone: 'teal' })
          ];
          CHUNKS.forEach(function (c, i) {
            out.push(chunkBox(c, 310, 112 + i * 62, 480, { sub: undefined, tip: c.src }));
          });
          out.push(note('Each chunk also remembers where it came from (file and page) — hover one to see. That is what will make a citation possible.', 512));
          return out;
        }
      },
      {
        chapter: 'The RAG idea',
        title: 'R — score every chunk against the question',
        text: '<p>Retrieval gives every chunk a <b>relevance score</b> for this question and sorts by it. The chunks have slid into score order.</p>' +
          '<p>These scores are <i>cosine similarities</i> between an <span class="term">embedding</span> of the question and an embedding of each chunk — tiny 3-number embeddings here, invented for the example. Lesson 3 computes them step by step; for now, read them as "how close in meaning".</p>' +
          '<p>The vacation chunk scores <b>' + byId('vac').score.toFixed(3) + '</b>. Sick leave is a close second at <b>' + byId('sick').score.toFixed(3) + '</b> — it is also about days off — and the laptop policy is last at ' + byId('laptop').score.toFixed(3) + '.</p>',
        scene: function () {
          var out = [
            title('Retrieval ranks chunks by relevance'),
            qBox({ x: 130, y: 120, w: 210, h: 74, size: 13.5, label: 'question' }),
            S.region({ key: 'kb', x: 290, y: 78, w: 520, h: 410, title: 'knowledge store — sorted by score', tone: 'teal' })
          ];
          CHUNKS.forEach(function (c) {
            var r = RANK[c.id];
            out.push(chunkBox(c, 310, 112 + r * 62, 480, { tip: c.src }));
            out.push(S.token({ key: 'sc-' + c.id, x: 830, y: 137 + r * 62, anchor: 'left', text: c.score.toFixed(3), tone: r === 0 ? 'green' : (r === 1 ? 'orange' : 'muted'), size: 15, bold: r < 2 }));
          });
          out.push(S.arrow({ key: 'a-search', from: 'q@bottom', to: 'kb@left', tone: 'accent', flow: true, label: 'search' }));
          out.push(note('Retrieval does not need to be perfect — it needs the right chunk somewhere near the top.', 512));
          return out;
        }
      },
      {
        chapter: 'The RAG idea',
        title: 'R — keep the top-k',
        text: '<p>We keep only the best <span class="term">top-k</span> chunks, with <b>k = ' + TOPK + '</b>. The other four are dimmed — still in the store, just not sent.</p>' +
          '<p>Why not send all six? With six chunks it would not matter. With six <i>million</i> chunks it matters a great deal: the prompt has a size limit, every token costs money, and burying the answer in noise makes the model more likely to pick the wrong sentence.</p>' +
          '<p>Why not k = 1? Because retrieval is a ranking, not an oracle. Keeping a couple of runners-up is cheap insurance in case the best chunk came second.</p>',
        scene: function () {
          var out = [
            title('Keep the top ' + TOPK + ', leave the rest'),
            qBox({ x: 130, y: 120, w: 210, h: 74, size: 13.5, label: 'question' }),
            S.region({ key: 'kb', x: 290, y: 78, w: 520, h: 410, title: 'knowledge store — sorted by score', tone: 'teal' })
          ];
          CHUNKS.forEach(function (c) {
            var r = RANK[c.id];
            out.push(chunkBox(c, 310, 112 + r * 62, 480, { dim: r >= TOPK, glow: r < TOPK, tip: c.src }));
            out.push(S.token({ key: 'sc-' + c.id, x: 830, y: 137 + r * 62, anchor: 'left', text: c.score.toFixed(3), tone: r === 0 ? 'green' : (r === 1 ? 'orange' : 'muted'), size: 15, bold: r < 2, dim: r >= TOPK }));
          });
          out.push(S.arrow({ key: 'kline', points: [[300, 236], [905, 236]], head: false, dashed: true, width: 2.5, tone: 'orange' }));
          out.push(S.text({ key: 'klbl', x: 912, y: 236, anchor: 'left', text: 'k = 2', size: 14, bold: true, tone: 'orange' }));
          out.push(note('Top-k = 2 → the vacation chunk and the sick-leave chunk go forward.', 512));
          return out;
        }
      },
      {
        chapter: 'The RAG idea',
        title: 'A — paste the chunks into the prompt',
        text: '<p><b>Augment</b> means: build a new prompt that contains <b>instructions</b>, the <span class="c-teal">retrieved chunks</span> (each tagged with its source) and the <span class="c-accent">question</span>.</p>' +
          '<p>Watch the two chunks and the question fly into the prompt. Nothing clever happens here — it is string formatting. But the instruction line matters: <i>"answer only from the context; if it is not there, say you don\'t know"</i>.</p>' +
          '<p>The prompt is about <b>' + RAG_TOK + ' tokens</b>: ' + TOPK + ' chunks budgeted at ~' + CHUNK_TOK + ' tokens each, plus ~' + OVERHEAD_TOK + ' for instructions and the question. (Our one-sentence chunks are far shorter; ' + CHUNK_TOK + ' is a typical real chunk.)</p>',
        scene: function () {
          var out = [
            title('The prompt now carries the facts'),
            S.region({ key: 'kb', x: 30, y: 78, w: 330, h: 410, title: 'knowledge store', tone: 'teal', dim: true })
          ];
          var rest = RANKED.slice(TOPK);
          rest.forEach(function (c, i) {
            out.push(chunkBox(c, 45, 112 + i * 62, 300, { dim: true, size: 12, h: 50 }));
          });
          out.push(S.region({ key: 'r-prompt', x: 400, y: 78, w: 570, h: 410, title: 'prompt sent to the LLM (~' + RAG_TOK + ' tokens)', tone: 'neutral' }));
          out.push(S.box({ key: 'sys', x: 420, y: 112, w: 530, h: 58, tone: 'muted', size: 13, style: 'text-align:left', text: 'Answer the question using ONLY the context below. Cite the source. If the answer is not in the context, say "I don\'t know".', label: 'instructions' }));
          TOP.forEach(function (c, i) {
            out.push(chunkBox(c, 420, 210 + i * 82, 530, { text: '[' + c.src + ']  ' + c.text, glow: false, label: i === 0 ? 'context' : undefined }));
          });
          out.push(qBox({ x: 685, y: 430, w: 530, h: 58, size: 14, text: 'Question: ' + QUESTION, label: undefined, style: 'text-align:left' }));
          return out;
        }
      },
      {
        chapter: 'The RAG idea',
        title: 'G — the same LLM writes a grounded answer',
        text: '<p><b>Generate</b>: the prompt goes to the very same <span class="c-purple">LLM</span> as before. This time the answer is in front of it, and it says:</p>' +
          '<p><span class="c-green">"New employees get 20 days of paid vacation per year, accrued monthly. [handbook.pdf, p.2]"</span></p>' +
          '<p>The answer is <span class="term">grounded</span>: every claim traces back to a passage in the prompt. The model also ignored the sick-leave chunk — reading two passages and picking the relevant one is exactly what LLMs are good at. And because each chunk carried its source, the answer comes with a <span class="term">citation</span> the new hire can click.</p>',
        scene: function () {
          return [
            title('Right answer, with a source', 'green'),
            S.region({ key: 'r-prompt', x: 30, y: 90, w: 330, h: 360, title: 'prompt (~' + RAG_TOK + ' tokens)', tone: 'neutral' }),
            S.box({ key: 'sys', x: 45, y: 122, w: 300, h: 58, tone: 'muted', size: 12, style: 'text-align:left', text: 'Answer using ONLY the context. Cite the source. Else say "I don\'t know".', label: undefined }),
            chunkBox(TOP[0], 45, 196, 300, { text: '[p.2] ' + TOP[0].text, size: 12, h: 62 }),
            chunkBox(TOP[1], 45, 272, 300, { text: '[p.2] ' + TOP[1].text, size: 12, h: 62, dim: true }),
            qBox({ x: 195, y: 382, w: 300, h: 58, size: 13, text: 'Question: ' + QUESTION, label: undefined }),
            llm({ x: 520, y: 270, w: 150, h: 90, glow: true, sub: 'same weights as before' }),
            S.arrow({ key: 'a-q', from: 'r-prompt', to: 'llm', tone: 'neutral', flow: true, width: 2.5 }),
            ans(RIGHT, 'green', { x: 830, y: 270, w: 260, h: 124, label: 'answer — grounded' }),
            S.arrow({ key: 'a-ans', from: 'llm', to: 'ans', tone: 'green', flow: true, width: 2.5 }),
            note('The citation comes for free: the model copies the source tag that was attached to the chunk it used.', 500)
          ];
        }
      },
      {
        chapter: 'The RAG idea',
        title: 'Same weights, different input',
        text: '<p>Put the two runs next to each other. The model in both rows is identical — <b>not a single weight changed</b>. The only difference is what was in the prompt.</p>' +
          '<div class="note key">RAG moves knowledge from the <b>weights</b> (fixed, hidden, uncheckable) into the <b>prompt</b> (fresh, visible, citable). The model\'s job shrinks from "remember the answer" to "read this and answer" — a job it does far more reliably.</div>' +
          '<p>That is also why RAG fixes all three gaps at once: the store can be updated today (no cutoff), it can hold private files (no blindness), and every chunk carries its source (citations).</p>',
        scene: function () {
          return [
            title('The knowledge moved from the weights into the prompt'),
            S.box({ key: 'row1-q', x: 40, y: 120, w: 230, h: 64, tone: 'accent', size: 14, text: 'question only' }),
            S.box({ key: 'row1-m', x: 390, y: 120, w: 160, h: 64, tone: 'purple', size: 18, bold: true, text: 'LLM' }),
            S.box({ key: 'row1-a', x: 680, y: 120, w: 280, h: 64, tone: 'red', size: 14, text: '"…15 days…"  ✗  no source' }),
            S.arrow({ key: 'r1a', from: 'row1-q', to: 'row1-m', tone: 'muted' }),
            S.arrow({ key: 'r1b', from: 'row1-m', to: 'row1-a', tone: 'red' }),
            S.box({ key: 'row2-q', x: 40, y: 290, w: 230, h: 90, tone: 'accent', size: 14, text: 'question\n+ 2 retrieved chunks', label: undefined }),
            S.box({ key: 'row2-c', x: 40, y: 390, w: 230, h: 30, tone: 'teal', size: 12.5, text: 'from the knowledge store' }),
            S.box({ key: 'row2-m', x: 390, y: 290, w: 160, h: 90, tone: 'purple', size: 18, bold: true, text: 'LLM' }),
            S.box({ key: 'row2-a', x: 680, y: 290, w: 280, h: 90, tone: 'green', size: 14, text: '"…20 days…"  ✓\n[handbook.pdf, p.2]' }),
            S.arrow({ key: 'r2a', from: 'row2-q', to: 'row2-m', tone: 'muted' }),
            S.arrow({ key: 'r2b', from: 'row2-m', to: 'row2-a', tone: 'green' }),
            S.arrow({ key: 'same', from: 'row1-m@bottom', to: 'row2-m@top', both: true, dashed: true, tone: 'purple', label: 'identical weights', labelDx: 70 }),
            note('Better answers, without training anything.', 470)
          ];
        }
      },
      {
        chapter: 'The RAG idea',
        title: 'The whole idea in code',
        text: '<p>Here is the entire RAG loop in about fifteen lines of Python, using the Anthropic SDK for the generation step. The highlighted lines are the three letters:</p>' +
          '<ul><li><span class="c-teal">R</span> — <code>search()</code> returns the top-k chunks (lessons 3–4 build it).</li>' +
          '<li><b>A</b> — an f-string pastes them into the prompt with their sources.</li>' +
          '<li><span class="c-green">G</span> — one ordinary model call.</li></ul>' +
          '<p>Notice what is <i>not</i> here: no training, no weight updates. That is why a first RAG prototype can be built in an afternoon.</p>',
        scene: function () {
          return [
            title('Retrieve, augment, generate'),
            S.code({
              key: 'code', x: 60, y: 76, w: 880, h: 420, title: 'rag_answer.py', lang: 'py', hl: [7, 10, 11, 12, 13, 16, 17, 18],
              code: 'import anthropic\n\nclient = anthropic.Anthropic()\nQUESTION = "How many vacation days do new employees get?"\n\n# R — retrieve the k most relevant chunks (built in lessons 3-4)\nchunks = search(QUESTION, k=2)   # [{"text": ..., "source": "handbook.pdf p.2"}, ...]\n\n# A — augment: paste them into the prompt, each tagged with its source\ncontext = "\\n".join(f"[{c[\'source\']}] {c[\'text\']}" for c in chunks)\nprompt = (f"Answer using ONLY the context. Cite the source.\\n"\n          f"If the answer is not there, say you don\'t know.\\n\\n"\n          f"Context:\\n{context}\\n\\nQuestion: {QUESTION}")\n\n# G — generate with an ordinary model call\nresponse = client.messages.create(\n    model="claude-opus-5-5", max_tokens=1024,\n    messages=[{"role": "user", "content": prompt}])\nprint(next(b.text for b in response.content if b.type == "text"))'
            })
          ];
        }
      },

      /* ======================= 4. The pipeline ======================= */
      {
        chapter: 'The pipeline',
        title: 'Two phases: indexing and querying',
        text: '<p>A real RAG system splits into two halves that run at different times.</p>' +
          '<ul><li><span class="c-teal">Indexing</span> (top) runs <b>offline</b> — once when you set things up, then again whenever a document changes. It turns files into a searchable store.</li>' +
          '<li><span class="c-accent">Querying</span> (bottom) runs <b>online</b>, every time someone asks a question, and has to be fast.</li></ul>' +
          '<p>The dashed arrow is the only connection between them: the query side searches the store the indexing side built. Each box is labelled with the lesson in this section that opens it up.</p>',
        scene: function () {
          return [title('The RAG pipeline — a map of this section')].concat(pipeline(null), [
            note('Indexing does the slow work ahead of time, so that querying only has to do a fast search plus one model call.', 520)
          ]);
        }
      },
      {
        chapter: 'The pipeline',
        title: 'Indexing: load, chunk, embed, store',
        text: '<p>Follow the files along the top row:</p>' +
          '<ol><li><b>Load</b> — read the PDF and Markdown into plain text, with page numbers kept.</li>' +
          '<li><b>Chunk</b> — cut the text into passages of a few hundred tokens.</li>' +
          '<li><b>Embed</b> — an <span class="c-purple">embedding model</span> turns each chunk into a vector of numbers that captures its meaning.</li>' +
          '<li><b>Store</b> — save every vector with its text and source in a <span class="c-teal">vector store</span> built for fast "nearest vector" search.</li></ol>' +
          '<p>Our handbook gives a handful of chunks. A company wiki gives millions — which is why the store needs clever indexing (lesson 4).</p>',
        scene: function () {
          return [title('Indexing — done ahead of time', 'teal')].concat(pipeline('idx', { glow: 'p-docs' }), [
            note('The embedding model here is a separate, smaller model from the LLM that writes answers.', 520)
          ]);
        }
      },
      {
        chapter: 'The pipeline',
        title: 'Querying: embed, search, prompt, generate',
        text: '<p>Now the bottom row, for one question:</p>' +
          '<ol><li><b>Embed</b> the question with the <i>same</i> embedding model, so question and chunks live in the same space.</li>' +
          '<li><b>Search</b> the store for the <span class="term">top-k</span> nearest chunk vectors.</li>' +
          '<li><b>Build the prompt</b> — instructions + chunks + question, exactly as we did by hand.</li>' +
          '<li><b>LLM</b> generates the answer and cites the chunks it used.</li></ol>' +
          '<p>Only the last step involves the big model. Everything before it is ordinary search — milliseconds.</p>',
        scene: function () {
          return [title('Querying — on every question', 'accent')].concat(pipeline('qry', { glow: 'p-ans' }), [
            note('Lesson 5 walks one question through this bottom row with every intermediate value shown.', 520)
          ]);
        }
      },
      {
        chapter: 'The pipeline',
        title: 'Updating knowledge = re-indexing one file',
        text: '<p>Next year Acme raises vacation to <b>25 days</b>. What has to change?</p>' +
          '<p>Only the top row, and only for one file: re-load, re-chunk and re-embed <code>handbook.pdf</code>, replace its old chunks in the store. That takes seconds. The <span class="c-purple">LLM</span> is not touched.</p>' +
          '<p>Compare this with the knowledge-cutoff gap: a plain LLM would need retraining to learn the new number. A RAG system answers correctly the minute the new file is indexed.</p>',
        scene: function () {
          return [title('A policy change touches the store, never the model')].concat(pipeline('idx', {
            glow: 'p-store', tone: { 'p-docs': 'orange' }, flowIdx: true
          }), [
            S.token({ key: 'v2', x: 110, y: 222, anchor: 'top', text: 'v2: 25 days', tone: 'orange', size: 13, pulse: true }),
            S.token({ key: 'nochg', x: 710, y: 455, anchor: 'top', text: 'unchanged', tone: 'purple', size: 12.5 }),
            note('Fresh knowledge costs one re-index, not one training run.', 520)
          ]);
        }
      },
      {
        chapter: 'The pipeline',
        title: 'Bonus: permissions come for free',
        text: '<p>Because the facts live in a store rather than in the weights, you can control <b>who sees which facts</b>.</p>' +
          '<p>Each chunk can carry metadata — <code>{"source": "salaries.xlsx", "access": "hr-only"}</code> — and the search simply skips chunks the asker may not read. A model trained on salaries could leak them to anyone who asks cleverly; a RAG system never puts them in the prompt in the first place.</p>' +
          '<p>Metadata filters are covered properly in lesson 6.</p>',
        scene: function () {
          return [
            title('Filter before the model ever sees it'),
            S.box({ key: 'pq', x: 110, y: 270, anchor: 'center', w: 170, h: 70, tone: 'accent', size: 14, text: 'question from\nan engineer' }),
            S.region({ key: 'kb', x: 290, y: 90, w: 360, h: 380, title: 'knowledge store', tone: 'teal' }),
            S.box({ key: 'pc1', x: 310, y: 130, w: 320, h: 56, tone: 'teal', size: 13, text: 'vacation policy\naccess: everyone' }),
            S.box({ key: 'pc2', x: 310, y: 210, w: 320, h: 56, tone: 'teal', size: 13, text: 'laptop policy\naccess: everyone' }),
            S.box({ key: 'pc3', x: 310, y: 290, w: 320, h: 56, tone: 'red', size: 13, text: 'salary bands\naccess: hr-only  🔒' }),
            S.box({ key: 'pc4', x: 310, y: 370, w: 320, h: 56, tone: 'red', size: 13, text: 'board minutes\naccess: execs-only  🔒' }),
            S.box({ key: 'pp', x: 830, y: 270, anchor: 'center', w: 220, h: 90, tone: 'neutral', size: 14, text: 'prompt\n(only chunks this\nuser may read)' }),
            S.arrow({ key: 'pa1', from: 'pq', to: 'kb', tone: 'accent' }),
            S.arrow({ key: 'pa2', from: 'pc1@right', to: 'pp@left', tone: 'teal' }),
            S.arrow({ key: 'pa3', from: 'pc2@right', to: 'pp@left', tone: 'teal' }),
            note('Red chunks are filtered out for this user. The model cannot reveal what it was never shown.', 500)
          ];
        }
      },

      /* ======================= 5. RAG vs alternatives ======================= */
      {
        chapter: 'RAG vs alternatives',
        title: 'Three ways to give a model new knowledge',
        text: '<p>RAG is not the only option. There are three ways to make a model answer from knowledge it was not trained on:</p>' +
          '<ul><li><span class="c-purple">Fine-tune</span> — train the model further on your documents, so the facts go <i>into the weights</i>.</li>' +
          '<li><span class="c-orange">Long context</span> — skip retrieval and paste <i>every</i> document into the prompt.</li>' +
          '<li><span class="c-teal">RAG</span> — paste <i>only the few relevant chunks</i> into the prompt.</li></ul>' +
          '<p>The next four steps compare them honestly. Each wins somewhere.</p>',
        scene: function () {
          return [title('Weights, whole context, or retrieved context?')].concat(columns(null), [
            S.box({ key: 'cx-ft', x: 180, y: 220, anchor: 'top', w: 260, h: 150, tone: 'neutral', size: 13.5, text: 'Your documents become\ntraining examples.\nThe model is changed.' }),
            S.box({ key: 'cx-lc', x: 500, y: 220, anchor: 'top', w: 260, h: 150, tone: 'neutral', size: 13.5, text: 'All your documents go\ninto every prompt.\nThe model is unchanged.' }),
            S.box({ key: 'cx-rag', x: 820, y: 220, anchor: 'top', w: 260, h: 150, tone: 'neutral', size: 13.5, text: 'A search picks a few\nchunks per question.\nThe model is unchanged.' }),
            note('The first puts knowledge in the weights. The other two put it in the prompt — they differ in how much.', 470)
          ]);
        }
      },
      {
        chapter: 'RAG vs alternatives',
        title: 'Fine-tuning teaches behaviour, not facts',
        text: '<p><span class="term">Fine-tuning</span> continues training on your examples. It is excellent at teaching a <b>style, format or skill</b>: always answer in JSON, speak like our support team, classify our ticket types.</p>' +
          '<p>It is a poor way to add <b>facts</b>:</p>' +
          '<ul><li>Facts blur — a model shown "20 days" a few times may still answer 15. It is the same next-token guessing, just nudged.</li>' +
          '<li>Every policy change means another training run.</li>' +
          '<li>It still cannot cite a page, and it cannot hide one employee\'s data from another.</li></ul>' +
          '<div class="note warn">"Fine-tune it on our docs" is the most common first instinct, and usually the wrong tool for question-answering. Fine-tune for <i>how</i> the model answers; use RAG for <i>what</i> it knows.</div>',
        scene: function () {
          return [title('Fine-tuning: great for style, weak for facts', 'purple')].concat(columns('ft'), [
            S.box({ key: 'cx-ft', x: 180, y: 220, anchor: 'top', w: 260, h: 220, tone: 'purple', size: 13.5, style: 'text-align:left', text: '✓ tone, format, skills\n✓ no extra prompt tokens\n\n✗ facts are fuzzy\n✗ retrain on every change\n✗ no citations\n✗ no per-user permissions' }),
            S.box({ key: 'cx-lc', x: 500, y: 220, anchor: 'top', w: 260, h: 150, tone: 'neutral', size: 13.5, text: 'All your documents go\ninto every prompt.\nThe model is unchanged.', dim: true }),
            S.box({ key: 'cx-rag', x: 820, y: 220, anchor: 'top', w: 260, h: 150, tone: 'neutral', size: 13.5, text: 'A search picks a few\nchunks per question.\nThe model is unchanged.', dim: true }),
            note('Fine-tuning and RAG are not rivals: many systems fine-tune for style and retrieve for facts.', 480)
          ]);
        }
      },
      {
        chapter: 'RAG vs alternatives',
        title: 'Long context: just paste everything?',
        text: '<p>Modern models have a large <span class="term">context window</span> — up to about 1,000,000 tokens. Our handbook is 3 pages, roughly <b>' + fmtInt(3 * TOK_PER_PAGE) + ' tokens</b> at ~' + TOK_PER_PAGE + ' tokens per page. Why not paste the whole thing into every prompt?</p>' +
          '<p>For a corpus this small, <b>you should</b>. No retrieval to build, nothing to go wrong in the search, and the model sees everything.</p>' +
          '<p>The trouble starts as the corpus grows: every question pays for every page, answers get slower, and models are measurably worse at finding one sentence buried in the middle of a huge prompt (often called "lost in the middle").</p>',
        scene: function () {
          return [title('Long context: simplest, until the corpus grows', 'orange')].concat(columns('lc'), [
            S.box({ key: 'cx-ft', x: 180, y: 220, anchor: 'top', w: 260, h: 220, tone: 'neutral', size: 13.5, style: 'text-align:left', text: '✓ tone, format, skills\n✓ no extra prompt tokens\n\n✗ facts are fuzzy\n✗ retrain on every change\n✗ no citations\n✗ no per-user permissions', dim: true }),
            S.box({ key: 'cx-lc', x: 500, y: 220, anchor: 'top', w: 260, h: 220, tone: 'orange', size: 13.5, style: 'text-align:left', text: '✓ nothing to build\n✓ model sees everything\n✓ can cite (it has the text)\n\n✗ cost grows with corpus\n✗ slower answers\n✗ hard ceiling: the window' }),
            S.box({ key: 'cx-rag', x: 820, y: 220, anchor: 'top', w: 260, h: 150, tone: 'neutral', size: 13.5, text: 'A search picks a few\nchunks per question.\nThe model is unchanged.', dim: true }),
            note('The next step lets you grow the corpus and watch where long context breaks.', 480)
          ]);
        }
      },
      {
        chapter: 'RAG vs alternatives',
        title: 'Try it: grow the corpus',
        text: '<p>Drag the slider to change the size of the document collection, from our 3-page handbook up to a 100,000-page company archive.</p>' +
          '<p>The bars show tokens <b>per question</b> on a log scale (each grid step is ×10):</p>' +
          '<ul><li><span class="c-orange">Long context</span> sends every page: pages × ' + TOK_PER_PAGE + ' + ' + OVERHEAD_TOK + ' tokens.</li>' +
          '<li><span class="c-teal">RAG</span> always sends ' + TOPK + ' chunks × ' + CHUNK_TOK + ' + ' + OVERHEAD_TOK + ' = <b>' + RAG_TOK + '</b> tokens, however big the corpus.</li></ul>' +
          '<p>Costs use an illustrative $' + PRICE_PER_M + ' per million input tokens. Past ' + fmtInt(WINDOW / TOK_PER_PAGE) + ' pages, long context does not just get expensive — the documents no longer fit in a ' + fmtInt(WINDOW) + '-token window at all.</p>' +
          '<div class="note scale">Real enterprise RAG systems index millions of chunks and still send only 5–20 of them per question — a few thousand tokens.</div>',
        scene: function (S2, ctx) {
          var v = ctx.state.lp == null ? Math.log10(3) : ctx.state.lp;
          var pages = Math.max(3, Math.round(Math.pow(10, v)));
          var lcTok = pages * TOK_PER_PAGE + OVERHEAD_TOK;
          var fits = lcTok <= WINDOW;
          var BASE = 470, TOPY = 120, H = BASE - TOPY, MAXLOG = 8;
          function hOf(t) { return Math.max(4, H * Math.log10(t) / MAXLOG); }
          var out = [
            title('Tokens per question as the corpus grows'),
            S.html({
              key: 'ui', x: 40, y: 110, w: 300, h: 110,
              html: '<div style="font-size:14px;font-weight:600;margin-bottom:6px">corpus size: <span id="pv">3</span> pages</div>' +
                '<input id="pg" type="range" min="0.4771" max="5" step="0.01" value="0.4771" style="width:100%">' +
                '<div style="font-size:12px;color:var(--muted);margin-top:4px">3 pages → 100,000 pages (log scale)</div>'
            }),
            S.box({ key: 'lc-cost', x: 40, y: 250, w: 300, h: 60, tone: fits ? 'orange' : 'red', size: 13.5, text: 'long context: ' + fmtInt(lcTok) + ' tokens\n≈ ' + usd(lcTok) + ' per question' }),
            S.box({ key: 'rag-cost', x: 40, y: 330, w: 300, h: 60, tone: 'teal', size: 13.5, text: 'RAG: ' + fmtInt(RAG_TOK) + ' tokens\n≈ ' + usd(RAG_TOK) + ' per question' }),
            S.box({ key: 'fit', x: 40, y: 410, w: 300, h: 60, tone: fits ? 'green' : 'red', bold: true, size: 13.5, text: fits ? 'fits in the 1M-token window' : 'does NOT fit: ' + (lcTok / WINDOW).toFixed(1) + '× the window' })
          ];
          [1, 2, 3, 4, 5, 6, 7, 8].forEach(function (e) {
            var y = BASE - H * e / MAXLOG;
            out.push(S.arrow({ key: 'grid' + e, points: [[420, y], [940, y]], head: false, tone: 'muted', width: 1, opacity: 0.45 }));
            out.push(S.text({ key: 'gl' + e, x: 412, y: y, anchor: 'right', text: e >= 6 ? (Math.pow(10, e - 6) + 'M') : (e >= 3 ? Math.pow(10, e - 3) + 'k' : String(Math.pow(10, e))), size: 11.5, tone: 'muted' }));
          });
          out.push(S.arrow({ key: 'win', points: [[420, BASE - hOf(WINDOW)], [940, BASE - hOf(WINDOW)]], head: false, tone: 'red', width: 2.5, dashed: true }));
          out.push(S.text({ key: 'winl', x: 940, y: BASE - hOf(WINDOW) - 6, anchor: 'br', text: 'context window (1M)', size: 12.5, tone: 'red', bold: true }));
          out.push(S.box({ key: 'bar-lc', x: 540, y: BASE, anchor: 'bl', w: 110, h: hOf(lcTok), tone: fits ? 'orange' : 'red', cls: 'fill', text: '', allowOverlap: true }));
          out.push(S.box({ key: 'bar-rag', x: 740, y: BASE, anchor: 'bl', w: 110, h: hOf(RAG_TOK), tone: 'teal', cls: 'fill', text: '', allowOverlap: true }));
          out.push(S.text({ key: 'bl-lc', x: 595, y: BASE + 10, anchor: 'top', text: 'long context', size: 13.5, tone: fits ? 'orange' : 'red', bold: true }));
          out.push(S.text({ key: 'bl-rag', x: 795, y: BASE + 10, anchor: 'top', text: 'RAG (top-2)', size: 13.5, tone: 'teal', bold: true }));
          out.push(S.text({ key: 'bv-lc', x: 595, y: BASE - hOf(lcTok) - 4, anchor: 'bottom', text: fmtInt(lcTok), size: 13, tone: fits ? 'orange' : 'red', mono: true }));
          out.push(S.text({ key: 'bv-rag', x: 795, y: BASE - hOf(RAG_TOK) - 4, anchor: 'bottom', text: fmtInt(RAG_TOK), size: 13, tone: 'teal', mono: true }));
          return out;
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var s = el.querySelector('#pg'), out = el.querySelector('#pv');
          if (!s) return;
          var v = ctx.state.lp == null ? Math.log10(3) : ctx.state.lp;
          s.value = String(v);
          out.textContent = fmtInt(Math.max(3, Math.round(Math.pow(10, v))));
          function onInput() {
            ctx.state.lp = parseFloat(s.value);
            out.textContent = fmtInt(Math.max(3, Math.round(Math.pow(10, ctx.state.lp))));
            ctx.refresh();
          }
          s.addEventListener('input', onInput);
          return function () { s.removeEventListener('input', onInput); };
        }
      },
      {
        chapter: 'RAG vs alternatives',
        title: 'Side by side',
        text: '<p>The whole comparison on one card. Read it as "which tool for which job":</p>' +
          '<ul><li>Small, stable corpus (a few hundred pages)? <span class="c-orange">Long context</span> is simplest.</li>' +
          '<li>Need a style, format or skill? <span class="c-purple">Fine-tune</span>.</li>' +
          '<li>Large, changing or permissioned knowledge, where answers must be checkable? <span class="c-teal">RAG</span>.</li></ul>' +
          '<p>Most of the knowledge companies care about falls in the last bucket, which is why RAG is the default architecture for "chat with our documents".</p>',
        scene: function () {
          var rows = [
            ['', 'Fine-tune', 'Long context', 'RAG'],
            ['knowledge lives in', 'weights', 'prompt (all)', 'prompt (top-k)'],
            ['update a fact', 'retrain', 'edit the file', 're-index the file'],
            ['citations', '✗', '✓', '✓'],
            ['per-user permissions', '✗', 'hard', '✓ (filters)'],
            ['tokens per question', 'question only', 'whole corpus', '~' + RAG_TOK],
            ['corpus size limit', 'none (but fuzzy)', 'the context window', 'practically none'],
            ['best for', 'style, format, skills', 'small, stable corpora', 'large, changing corpora']
          ];
          var tone = ['', 'var(--t-purple)', 'var(--t-orange)', 'var(--t-teal)'];
          var h = '<table style="width:100%;border-collapse:collapse;font-size:14px">';
          rows.forEach(function (r, i) {
            h += '<tr style="border-bottom:1px solid var(--border)">';
            r.forEach(function (c, j) {
              var st = 'padding:7px 10px;text-align:' + (j ? 'center' : 'left') + ';';
              if (i === 0) st += 'font-weight:700;color:' + tone[j] + ';font-size:15px;';
              else if (j === 0) st += 'color:var(--muted);font-weight:600;';
              h += '<td style="' + st + '">' + c + '</td>';
            });
            h += '</tr>';
          });
          h += '</table>';
          return [
            title('Fine-tuning vs long context vs RAG'),
            S.html({ key: 'tbl', x: 70, y: 80, w: 860, h: 360, html: h }),
            note('They combine: fine-tune a model for your house style, then feed it retrieved chunks; or retrieve a generous top-k into a long context.', 470)
          ];
        }
      },

      /* ======================= 6. Limits ======================= */
      {
        chapter: 'Where RAG fails',
        title: 'Bad retrieval → confident wrong answer',
        text: '<p>RAG has a new failure mode. Suppose the retriever is worse than ours — or the vacation sentence was cut in half by careless chunking — and the top hit is the <b>sick-leave</b> chunk.</p>' +
          '<p>The model faithfully answers from what it was given: <span class="c-red">"New employees get 10 days… [handbook.pdf, p.2]"</span>. Wrong — and now it even has a citation, which makes it <i>more</i> convincing.</p>' +
          '<div class="note warn">The generator can only be as good as the retriever. When a RAG answer is wrong, look at the retrieved chunks first: most "the LLM got it wrong" bugs are really "the search returned the wrong text" bugs.</div>',
        scene: function () {
          var sick = byId('sick');
          return [
            title('Garbage retrieved, garbage generated', 'red'),
            qBox({ x: 120, y: 160, w: 200, h: 80, size: 13.5, label: 'question' }),
            S.box({ key: 'badret', x: 120, y: 310, anchor: 'center', w: 200, h: 70, tone: 'red', size: 14, text: 'a weaker retriever\n(top-1 only)' }),
            S.arrow({ key: 'br1', from: 'q', to: 'badret', tone: 'accent' }),
            chunkBox(sick, 290, 280, 290, { tone: 'red', text: '[p.2] ' + sick.text, h: 62, label: 'retrieved (wrong chunk)' }),
            S.arrow({ key: 'br2', from: 'badret', to: 'ch-sick', tone: 'red' }),
            llm({ x: 690, y: 311, w: 130, h: 80, sub: '' }),
            S.arrow({ key: 'br3', from: 'ch-sick', to: 'llm', tone: 'red' }),
            ans('"New employees get 10 days\nof paid leave per year."\n[handbook.pdf, p.2]', 'red', { x: 690, y: 460, w: 280, h: 90, label: undefined }),
            S.arrow({ key: 'br4', from: 'llm', to: 'ans', tone: 'red' }),
            S.box({ key: 'missed', x: 290, y: 130, w: 290, h: 62, tone: 'teal', size: 13, text: byId('vac').text, dim: true, label: 'the right chunk — never retrieved' })
          ];
        }
      },
      {
        chapter: 'Where RAG fails',
        title: 'When the answer is not in the documents',
        text: '<p>Ask <span class="c-accent">"How many vacation days after five years?"</span> The handbook never says. Retrieval still returns its top 2 — the closest chunks are about vacation — because a search <b>always</b> returns something.</p>' +
          '<p>Without guidance the model may stretch "20 days for new employees" into an invented answer. That is why the prompt said <i>"If the answer is not in the context, say you don\'t know"</i>, and why good systems also show the user the retrieved sources.</p>' +
          '<p>Measuring how often this happens — is the answer supported by the chunks? did we retrieve the right chunks at all? — is lesson 7, <i>Evaluating RAG</i>.</p>',
        scene: function () {
          return [
            title('A search always returns something'),
            S.box({ key: 'q', x: 140, y: 150, anchor: 'center', w: 220, h: 80, tone: 'accent', size: 14, bold: true, text: '"How many vacation\ndays after 5 years?"', label: 'question' }),
            chunkBox(TOP[0], 300, 112, 330, { text: '[p.2] ' + TOP[0].text, h: 62, label: 'top-2 retrieved' }),
            chunkBox(TOP[1], 300, 186, 330, { text: '[p.2] ' + TOP[1].text, h: 62 }),
            S.box({ key: 'gapnote', x: 300, y: 270, w: 330, h: 40, tone: 'muted', size: 13, text: 'neither chunk mentions 5 years' }),
            S.box({ key: 'bad', x: 690, y: 112, w: 280, h: 82, tone: 'red', size: 13.5, text: '"After 5 years you get\n25 days."  ✗ invented', label: 'no instruction' }),
            S.box({ key: 'good', x: 690, y: 240, w: 280, h: 82, tone: 'green', size: 13.5, text: '"The handbook does not say.\nNew employees get 20 days\n[p.2]; ask HR about tenure."', label: 'with "say you don\'t know"' }),
            note('A grounded "I don\'t know" is a correct answer. A fluent guess with a citation is the worst kind of wrong.', 400)
          ];
        }
      },
      {
        chapter: 'Where RAG fails',
        title: 'What you now know, and what comes next',
        text: '<p>You have seen the whole argument for RAG:</p>' +
          '<ul><li>An LLM alone answers from frozen weights — stale, blind to private data, uncheckable, and it guesses when it does not know.</li>' +
          '<li>RAG retrieves the relevant chunks, puts them in the prompt and lets the same model answer from them, with citations.</li>' +
          '<li>It beats fine-tuning for facts, and beats long context once the corpus is large or changing.</li></ul>' +
          '<p>The rest of this section opens each box of the pipeline. Next up: how <code>handbook.pdf</code> becomes clean text and then good chunks — because, as you just saw, a badly cut chunk can sink the whole system.</p>',
        scene: function () {
          return [title('Next: lesson 2 — loading & chunking')].concat(pipeline('idx', {
            glow: 'p-chunk', tone: { 'p-load': 'orange', 'p-chunk': 'orange' }
          }), [
            note('Every later lesson zooms into one or two of these boxes. You will always know where you are on this map.', 520)
          ]);
        }
      }
    ],

    summary: [
      'An LLM on its own only knows what was frozen into its <b>weights</b> at training time: nothing after its <b>knowledge cutoff</b>, nothing private, and nothing it can cite.',
      'When that knowledge is missing it does not stop — it produces the most <b>likely</b> answer, which can be fluent, confident and wrong (a <b>hallucination</b>).',
      '<b>RAG</b> = Retrieve the most relevant chunks, Augment the prompt with them, Generate the answer — with the model itself unchanged.',
      'A RAG system has two halves: <b>indexing</b> (load → chunk → embed → store, offline) and <b>querying</b> (embed → search top-k → prompt → LLM, online).',
      'Fine-tune for <b>style and skills</b>; use long context for <b>small, stable</b> corpora; use RAG for <b>large, changing, permissioned</b> knowledge that must be checkable.',
      'The answer can only be as good as the retrieval: a wrong chunk produces a confident, cited, wrong answer.'
    ],

    quiz: [
      {
        q: 'Acme changes its vacation policy today. With a RAG system, what has to happen before the chatbot gives the new number?',
        options: ['Fine-tune the LLM on the new handbook', 'Re-index the changed handbook (load, chunk, embed, store)', 'Wait for the model provider to release a model with a later cutoff', 'Nothing — the LLM will infer it'],
        answer: 1,
        why: 'In RAG the facts live in the store, not in the weights. Re-indexing one file replaces its chunks, and the very next question retrieves the new text. The LLM is never retrained.'
      },
      {
        q: 'Why does a plain LLM answer "15 days" instead of saying it does not know?',
        options: ['It is lying to seem helpful', 'Its weights contain Acme\'s old policy', 'It generates the most probable continuation, and "15" is common for companies in general', 'Its context window is too small'],
        answer: 2,
        why: 'Generation picks likely tokens. Without any information about Acme, the likeliest number is the one most companies use. Nothing inside the model distinguishes "likely" from "true for this company".'
      },
      {
        q: 'Your corpus is a single 5-page FAQ that changes once a year. What is the simplest approach that works?',
        options: ['Fine-tune a model on it', 'Paste the whole FAQ into the prompt (long context)', 'Build a vector store with HNSW indexing', 'Train a new model from scratch'],
        answer: 1,
        why: 'Five pages is a couple of thousand tokens — cheap to include in full on every question, with nothing to build and nothing for retrieval to miss. RAG starts paying off when the corpus is large, changing or permissioned.'
      },
      {
        q: 'A RAG chatbot answers "10 days" with a citation to the sick-leave paragraph. Where should you look first?',
        options: ['The LLM\'s temperature setting', 'The retrieved chunks — the vacation chunk was probably not retrieved', 'The model\'s knowledge cutoff', 'The embedding dimension of the LLM'],
        answer: 1,
        why: 'The model answered faithfully from the text it was handed. A cited-but-wrong answer almost always means retrieval (or chunking) delivered the wrong passage.'
      },
      {
        q: 'Which of these is fine-tuning genuinely the better tool for?',
        options: ['Answering questions about this week\'s policy updates', 'Making every answer follow the company\'s support-ticket format and tone', 'Hiding salary data from non-HR users', 'Providing page-level citations'],
        answer: 1,
        why: 'Fine-tuning changes behaviour well — style, format, skills. Fresh facts, permissions and citations all need the knowledge to stay outside the weights, which is what RAG provides.'
      }
    ]
  });
})();
