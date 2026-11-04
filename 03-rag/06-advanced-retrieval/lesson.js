/* 03-rag / 06 — Advanced Retrieval
   Hybrid search (BM25 + dense, fused with RRF), cross-encoder re-ranking,
   query rewriting (conversational, multi-query, HyDE) and metadata filters.
   Every score on the stage is computed below from the toy chunks. */

(function () {
  'use strict';

  /* ================= the toy corpus ================= */
  var CH = [
    { id: 'vac', name: 'vacation', src: 'handbook.pdf p.2', text: 'New employees receive 20 days of paid vacation per year, accrued monthly.', e: [0.95, 0.30, 0.05] },
    { id: 'sick', name: 'sick leave', src: 'handbook.pdf p.2', text: 'Employees get 10 days of paid sick leave per year.', e: [0.75, 0.55, 0.15] },
    { id: 'hol', name: 'holidays', src: 'handbook.pdf p.3', text: 'The office closes on 11 public holidays each year.', e: [0.55, 0.60, 0.30] },
    { id: 'rem', name: 'remote work', src: 'handbook.pdf p.3', text: 'Staff may work remotely up to 2 days per week with manager approval.', e: [0.30, 0.70, 0.45] },
    { id: 'lap', name: 'laptop', src: 'it-policy.md', text: 'New employees receive a laptop on their first day.', e: [0.25, 0.30, 0.90] },
    { id: 'exp', name: 'expenses', src: 'handbook.pdf p.3', text: 'Expenses over $50 need a receipt and manager approval.', e: [0.10, 0.40, 0.85] }
  ];
  var OLD = { id: 'old', name: 'vacation (2022)', src: 'handbook-2022.pdf', text: 'New employees receive 15 days of paid vacation per year.', e: [0.94, 0.32, 0.07] };
  var BY = {};
  CH.concat([OLD]).forEach(function (c) { BY[c.id] = c; });
  var IDS = CH.map(function (c) { return c.id; });
  var SHORT = { vac: 'vacation', sick: 'sick', hol: 'holiday', rem: 'remote', lap: 'laptop', exp: 'expense' };

  var Q = 'How many vacation days do new employees get?';
  var QE = [0.9, 0.4, 0.1];
  var HYDE = 'New hires typically get around 15 days of paid vacation a year.';
  var HE = [0.93, 0.33, 0.06];

  /* ---- dense: cosine similarity ---- */
  function cos(a, b) {
    var d = 0, na = 0, nb = 0;
    for (var i = 0; i < a.length; i++) { d += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    return d / Math.sqrt(na * nb);
  }
  var DENSE = {};
  CH.forEach(function (c) { DENSE[c.id] = cos(QE, c.e); });
  DENSE.old = cos(QE, OLD.e);

  /* ---- sparse: BM25 ---- */
  var STOP = 'a an the of on per with and for do how many get to up may what is over need each their'.split(' ');
  function tok(s) {
    return s.toLowerCase().replace(/[^a-z0-9$ ]/g, ' ').split(/\s+/).filter(function (w) { return w && STOP.indexOf(w) < 0; });
  }
  function rawTok(s) { return s.toLowerCase().replace(/[^a-z0-9$ ]/g, ' ').split(/\s+/).filter(Boolean); }
  CH.forEach(function (c) { c.t = tok(c.text); });
  var N = CH.length;
  var AVG = CH.reduce(function (s, c) { return s + c.t.length; }, 0) / N;
  var K1 = 1.2, B = 0.75;
  function df(w) { return CH.filter(function (c) { return c.t.indexOf(w) >= 0; }).length; }
  function idf(w) { var d = df(w); return Math.log((N - d + 0.5) / (d + 0.5) + 1); }
  function tf(c, w) { return c.t.filter(function (x) { return x === w; }).length; }
  function termScore(c, w) {
    var f = tf(c, w);
    return idf(w) * f * (K1 + 1) / (f + K1 * (1 - B + B * c.t.length / AVG));
  }
  function bm25(c, terms) { return terms.reduce(function (s, w) { return s + termScore(c, w); }, 0); }
  var QT = tok(Q);                                  // vacation, days, new, employees
  var QSTOP = rawTok(Q).filter(function (w) { return STOP.indexOf(w) >= 0; });
  var BM = {};
  CH.forEach(function (c) { BM[c.id] = bm25(c, QT); });

  function rankBy(scores, ids, keepZero) {
    return ids.filter(function (id) { return keepZero || scores[id] > 0; })
      .slice().sort(function (a, b) { return scores[b] - scores[a]; });
  }
  var D_ORDER = rankBy(DENSE, IDS, true);           // vac sick hol rem lap exp
  var B_ORDER = rankBy(BM, IDS, false);             // vac lap sick rem  (hol, exp score 0)

  /* blind-spot queries */
  var PTO_T = tok("What's the PTO allowance?");
  var PTO_MAX = Math.max.apply(null, CH.map(function (c) { return bm25(c, PTO_T); }));
  var USD_T = tok('What is the $50 rule?');
  var USD = {}; CH.forEach(function (c) { USD[c.id] = bm25(c, USD_T); });
  var FOLLOW = 'And for part-time staff?';
  var FOLLOW_T = tok(FOLLOW);
  var FOLLOW_BM = {}; CH.forEach(function (c) { FOLLOW_BM[c.id] = bm25(c, FOLLOW_T); });
  var FOLLOW_TOP = rankBy(FOLLOW_BM, IDS, false)[0];

  /* ---- reciprocal rank fusion ---- */
  var RRF_K = 60;
  function rankOf(order, id) { var i = order.indexOf(id); return i < 0 ? null : i + 1; }
  var RRF = {};
  IDS.forEach(function (id) {
    var s = 0, rd = rankOf(D_ORDER, id), rb = rankOf(B_ORDER, id);
    if (rd) s += 1 / (RRF_K + rd);
    if (rb) s += 1 / (RRF_K + rb);
    RRF[id] = s;
  });
  var F_ORDER = rankBy(RRF, IDS, true);             // vac sick lap rem hol exp
  var TOP5 = F_ORDER.slice(0, 5);

  /* ---- cross-encoder output (toy model scores, relevance in 0..1) ---- */
  var CE = { vac: 0.96, sick: 0.41, hol: 0.22, lap: 0.06, rem: 0.04, exp: 0.02 };
  var R_ORDER = TOP5.slice().sort(function (a, b) { return CE[b] - CE[a]; });

  /* ---- HyDE ---- */
  var HY = { qv: cos(QE, BY.vac.e), qs: cos(QE, BY.sick.e), hv: cos(HE, BY.vac.e), hs: cos(HE, BY.sick.e) };

  /* ---- metadata ---- */
  var META = {
    vac: { year: 2025, status: 'current' }, sick: { year: 2025, status: 'current' },
    hol: { year: 2025, status: 'current' }, rem: { year: 2025, status: 'current' },
    lap: { year: 2025, status: 'current' }, exp: { year: 2025, status: 'current' },
    old: { year: 2022, status: 'archived' }
  };
  var ALL7 = IDS.concat(['old']);
  var D7 = rankBy(DENSE, ALL7, true);              // old vac sick ...
  var CUR = ALL7.filter(function (id) { return META[id].status === 'current'; });
  var D_CUR = rankBy(DENSE, CUR, true);

  function f3(v) { return v.toFixed(3); }
  function f4(v) { return v.toFixed(4); }

  /* ================= shared drawing helpers ================= */
  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w) {
    return LV.S.text({ key: 'n', x: 500, y: y || 500, anchor: 'top', w: w || 780, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  function query(y, opts) {
    opts = opts || {};
    return LV.S.token({ key: 'q', x: 500, y: y == null ? 72 : y, anchor: 'top', text: opts.text || Q, tone: 'accent', size: opts.size || 15, glow: opts.glow, dim: opts.dim });
  }
  /* a ranked column of chunk boxes; keys are prefix + chunk id so a re-order animates */
  function column(prefix, order, x, y, opts) {
    opts = opts || {};
    var out = [], gap = opts.gap || 46, w = opts.w || 250;
    order.forEach(function (id, i) {
      var sc = opts.score ? opts.score(id) : null;
      var tone = opts.tone ? opts.tone(id, i) : (id === 'vac' ? 'green' : 'teal');
      out.push(LV.S.box({
        key: prefix + id, x: x, y: y + i * gap, w: w, h: 36, tone: tone, size: 14, mono: true,
        text: (opts.noRank ? '' : (i + 1) + '. ') + BY[id].name + (sc != null ? '   ' + sc : ''),
        dim: opts.dim ? opts.dim(id, i) : false, from: opts.from ? opts.from(id) : undefined,
        glow: opts.glow ? opts.glow(id, i) : false
      }));
    });
    return out;
  }
  function header(key, x, y, text, tone, w) {
    return LV.S.text({ key: key, x: x + (w || 250) / 2, y: y, anchor: 'bottom', text: text, size: 14, bold: true, tone: tone, cls: 'center' });
  }

  /* roadmap boxes, reused in the first and last chapters */
  function roadmap(active, flow) {
    var S = LV.S, items = [
      { k: 'rm.rw', t: 'rewrite\nthe query', tone: 'purple' },
      { k: 'rm.hy', t: 'hybrid search\nBM25 + dense', tone: 'teal' },
      { k: 'rm.mf', t: 'metadata\nfilters', tone: 'neutral' },
      { k: 'rm.rr', t: 're-rank\ncross-encoder', tone: 'purple' },
      { k: 'rm.llm', t: 'LLM\nanswers', tone: 'green' }
    ];
    var out = [];
    items.forEach(function (it, i) {
      out.push(S.box({ key: it.k, x: 70 + i * 180, y: 250, w: 140, h: 74, text: it.t, tone: active && active !== it.k ? 'muted' : it.tone, bold: true, size: 14, glow: active === it.k }));
      if (i) out.push(S.arrow({ key: 'rm.a' + i, from: items[i - 1].k, to: it.k, tone: 'muted', flow: !!flow }));
    });
    return out;
  }

  /* ================= the lesson ================= */
  LV.create({
    glossary: {
      'dense retrieval': 'Search by meaning: embed the question and every chunk as vectors and return the chunks with the highest cosine similarity.',
      'sparse retrieval': 'Search by exact words. Each chunk is represented by the words it contains (a vector that is mostly zeros), and matching words score points.',
      'BM25': 'Best Match 25 — the classic keyword-ranking formula. A chunk scores points for each query word it contains, more for rare words, with diminishing returns for repeats and a penalty for long chunks.',
      'stopword': 'A very common word (the, of, do, how) that carries almost no information and is dropped before keyword matching.',
      'term frequency': 'How many times a word appears in one chunk.',
      'IDF': 'Inverse document frequency: a weight that is high for words that appear in few chunks and low for words that appear everywhere.',
      'stemming': 'Cutting words down to a common root (days → day, accrued → accru) so different forms of a word match each other.',
      'hybrid search': 'Running a keyword search and a vector search on the same question and merging the two ranked lists.',
      'RRF': 'Reciprocal Rank Fusion: merge ranked lists by giving each item 1 / (k + rank) points from every list it appears in. Uses ranks only, never raw scores.',
      'bi-encoder': 'An embedding model that encodes the question and each chunk separately into vectors, compared afterwards with cosine similarity. Chunk vectors can be precomputed.',
      'cross-encoder': 'A model that reads the question and one chunk together in a single pass and outputs one relevance score. Much more accurate, but nothing can be precomputed.',
      're-ranking': 'A second, more expensive scoring pass over only the top candidates from the first search, used to reorder them.',
      'query rewriting': 'Using an LLM to turn the user\'s message into a better search query before retrieving.',
      'multi-query': 'Generating several rephrasings of the question, retrieving for each one, and fusing the results.',
      'HyDE': 'Hypothetical Document Embeddings: ask an LLM to write a fake answer, embed that, and search with it — answers look more like answer chunks than questions do.',
      'metadata': 'Structured fields stored next to each chunk: source file, date, department, version, access level.',
      'pre-filtering': 'Applying a metadata filter before the nearest-neighbour search, so top-k is chosen only from allowed chunks.',
      'post-filtering': 'Running the search first and removing disallowed chunks afterwards — which can leave fewer than k results.',
      'recall': 'Of the chunks that should have been found, the fraction that actually were.'
    },

    steps: [
      /* ================= 1. where plain retrieval slips ================= */
      {
        chapter: 'Where it slips',
        title: 'Where we left off: dense top-k',
        text: '<p>This is the retriever from the last lesson. The <span class="c-accent">question</span> is embedded, compared with every <span class="c-teal">chunk</span> by cosine similarity, and the top few go into the prompt. That is <span class="term">dense retrieval</span> — search by meaning.</p>' +
          '<p>On our running question it works: the <span class="c-green">vacation</span> chunk wins with ' + f3(DENSE.vac) + ', sick leave is second with ' + f3(DENSE.sick) + '.</p>' +
          '<p>So why does this lesson exist? Because the winner here is only <b>' + f3(DENSE.vac - DENSE.sick) + '</b> ahead, and on real questions dense search fails in predictable ways. Everything in this lesson is a fix for one of those ways.</p>',
        deeper: '<p>The toy embeddings are 3-dimensional. The query is <code>[' + QE.join(', ') + ']</code> and the vacation chunk is <code>[' + BY.vac.e.join(', ') + ']</code>. Real embedding models produce 384–3072 dimensions, but cosine similarity is computed the same way.</p>',
        scene: function (S) {
          return [
            title('Dense retrieval: cosine similarity to every chunk'),
            query(72),
            S.bars({ key: 'dbar', x: 150, y: 140, w: 700, h: 260, values: IDS.map(function (id) { return DENSE[id]; }), labels: IDS.map(function (id) { return BY[id].name; }), max: 1, tone: 'teal', hl: 0, hlTone: 'green', digits: 3, label: 'cosine(question, chunk)' }),
            note('Six chunks from handbook.pdf and it-policy.md. The top-k (here k = 3) go to the LLM. Close scores are normal: everything in an HR handbook is "about employees".', 470)
          ];
        }
      },
      {
        chapter: 'Where it slips',
        title: 'Two blind spots',
        text: '<p>Two failure modes show up in every real RAG system:</p>' +
          '<ul><li><b>Exact tokens.</b> Ask <i>"What is the $50 rule?"</i>. An embedding squashes a whole sentence into one vector, and to that vector <code>$50</code> and <code>$500</code> look almost the same. Product codes, error IDs, names and numbers get blurred.</li>' +
          '<li><b>Different words, same meaning.</b> Ask <i>"What\'s the PTO allowance?"</i>. No chunk contains "PTO" or "allowance", so a word-matching search scores <b>' + PTO_MAX.toFixed(1) + '</b> for every chunk — while an embedding model knows PTO ≈ paid vacation.</li></ul>' +
          '<p>The two failures are mirror images. That is the core idea of the next two chapters: run <b>both</b> kinds of search and combine them.</p>',
        scene: function (S) {
          return [
            title('Meaning search and word search fail differently'),
            S.region({ key: 'bl', x: 60, y: 110, w: 420, h: 330, title: 'query with an exact token', tone: 'orange' }),
            S.region({ key: 'br', x: 520, y: 110, w: 420, h: 330, title: 'query with a synonym', tone: 'orange' }),
            S.token({ key: 'bq1', x: 270, y: 150, anchor: 'top', text: 'What is the $50 rule?', tone: 'accent', size: 15 }),
            S.token({ key: 'bq2', x: 730, y: 150, anchor: 'top', text: "What's the PTO allowance?", tone: 'accent', size: 15 }),
            S.box({ key: 'b1d', x: 90, y: 220, w: 360, h: 74, tone: 'red', size: 13.5, text: 'dense: "$50", "$500" and "$5" embed\nalmost identically — the number is blurred', label: 'meaning search' }),
            S.box({ key: 'b1s', x: 90, y: 330, w: 360, h: 74, tone: 'green', size: 13.5, text: 'keywords: "$50" is a rare token, only the\nexpenses chunk has it → BM25 ' + USD.exp.toFixed(2), label: 'word search' }),
            S.box({ key: 'b2d', x: 550, y: 220, w: 360, h: 74, tone: 'green', size: 13.5, text: 'dense: PTO ≈ "paid time off" ≈ vacation,\nso the vacation chunk still ranks first', label: 'meaning search' }),
            S.box({ key: 'b2s', x: 550, y: 330, w: 360, h: 74, tone: 'red', size: 13.5, text: 'keywords: no chunk contains "pto" or\n"allowance" → every chunk scores ' + PTO_MAX.toFixed(1), label: 'word search' }),
            note('Green = finds the right chunk, red = misses it. Neither search wins both columns.', 480)
          ];
        }
      },
      {
        chapter: 'Where it slips',
        title: 'The toolkit, in pipeline order',
        text: '<p>Here is the whole lesson as one pipeline. Each box is a technique you can add on top of the basic retriever, and each one fixes a specific failure:</p>' +
          '<ul><li><span class="c-purple">Rewrite</span> — the user\'s message is a bad search query (vague follow-ups, odd phrasing).</li>' +
          '<li><span class="c-teal">Hybrid search</span> — the two blind spots you just saw.</li>' +
          '<li><b>Metadata filters</b> — the right-looking chunk is from the wrong document, year or department.</li>' +
          '<li><span class="c-purple">Re-rank</span> — the right chunk was found but ranked too low to make the top-k.</li></ul>' +
          '<p>We will build them in the order that makes each one easiest to understand, then put them back together at the end.</p>',
        deeper: '<p>None of these is mandatory. A good default for a new project is hybrid search plus a re-ranker; add rewriting and filters when your evaluation (next lesson) shows the failures they fix.</p>',
        scene: function (S) {
          return [title('Four upgrades to the retriever')].concat(roadmap(null, false), [
            S.token({ key: 'q', x: 140, y: 170, anchor: 'top', text: 'question', tone: 'accent', size: 14 }),
            S.arrow({ key: 'rm.in', from: 'q', to: 'rm.rw', tone: 'accent' }),
            note('Chapters 2–3: hybrid search · chapter 4: re-ranking · chapter 5: rewriting · chapter 6: filters · chapter 7: all of it together.', 400)
          ]);
        }
      },

      /* ================= 2. BM25 ================= */
      {
        chapter: 'BM25 keyword search',
        title: 'Step 1: turn text into words',
        text: '<p>Keyword search starts by chopping the question into words: lowercase it, strip punctuation, split on spaces.</p>' +
          '<p>Then it throws away <span class="term">stopword</span>s — <span class="c-red">' + QSTOP.join(', ') + '</span> — because they appear in almost every sentence and say nothing about the topic. What is left is the four <span class="c-orange">query terms</span> that will be matched: <code>' + QT.join(', ') + '</code>.</p>' +
          '<p>Every chunk goes through the same treatment at indexing time. The vacation chunk keeps ' + BY.vac.t.length + ' words.</p>' +
          '<div class="note">This is called <span class="term">sparse retrieval</span>: a chunk is represented by which words it contains — a vector with one slot per vocabulary word, almost all of them zero.</div>',
        scene: function (S) {
          var out = [title('Lowercase, split, drop stopwords'), query(72)];
          var words = rawTok(Q);
          function row(list, size, y, keyp, toneOf, opts) {
            var cw = size * 0.62, pad = 22, gap = 14;
            var widths = list.map(function (w) { return w.length * cw + pad; });
            var total = widths.reduce(function (a, b) { return a + b; }, 0) + gap * (list.length - 1);
            var x = 500 - total / 2;
            list.forEach(function (w, i) {
              var t = toneOf(w);
              out.push(S.token({ key: keyp + i, x: x + widths[i] / 2, y: y, anchor: 'top', text: w, tone: t.tone, size: size, dim: t.dim, glow: t.glow, from: opts && opts.from }));
              x += widths[i] + gap;
            });
          }
          row(words, 15, 180, 'w', function (w) { var st = STOP.indexOf(w) >= 0; return { tone: st ? 'red' : 'orange', dim: st }; }, { from: 'q' });
          out.push(S.text({ key: 'wl', x: 500, y: 236, anchor: 'top', text: 'red = stopwords (dropped)   ·   orange = query terms (kept)', size: 13, tone: 'muted' }));
          out.push(S.box({ key: 'vtxt', x: 500, y: 310, anchor: 'top', w: 760, h: 40, tone: 'teal', size: 14, text: '"' + BY.vac.text + '"', label: 'vacation chunk, as stored' }));
          row(BY.vac.t, 14, 400, 'vt', function (w) { var hit = QT.indexOf(w) >= 0; return { tone: hit ? 'orange' : 'teal', glow: hit }; });
          out.push(note('After the same cleanup the chunk has ' + BY.vac.t.length + ' words. All four query terms appear in it (glowing).', 470));
          return out;
        }
      },
      {
        chapter: 'BM25 keyword search',
        title: 'Step 2: count matches — term frequency',
        text: '<p>The matrix counts how many times each <span class="c-orange">query term</span> (columns) appears in each <span class="c-teal">chunk</span> (rows). This count is the <span class="term">term frequency</span>, tf. Shape: <b>6 chunks × 4 terms</b>.</p>' +
          '<p>The vacation row is all ones — it contains every term. The laptop row has <code>new</code> and <code>employees</code>, which is a warning sign: it will score points for words that have nothing to do with vacation.</p>' +
          '<div class="note warn">Look at the laptop chunk: <i>"on their first <b>day</b>"</i>. That is "day", not "days", so it gets 0 in the days column. Plain keyword search is literal. Real systems add <span class="term">stemming</span> so day/days and accrue/accrued match.</div>',
        scene: function (S) {
          var data = CH.map(function (c) { return QT.map(function (w) { return tf(c, w); }); });
          return [
            title('Term frequency: chunks × query terms'),
            S.matrix({ key: 'tf', x: 330, y: 120, data: data, cell: 86, cellH: 42, gap: 5, tone: 'teal', rowLabels: CH.map(function (c) { return c.name; }), colLabels: QT, showShape: '6 × 4', hl: [{ rows: [0], tone: 'green' }, { cells: [[4, 2], [4, 3]], tone: 'orange' }], label: 'tf' }),
            note('Green row = the chunk we want. Orange cells = the laptop chunk scoring on "new employees" — words, not meaning.', 470)
          ];
        }
      },
      {
        chapter: 'BM25 keyword search',
        title: 'Step 3: rare words are worth more — IDF',
        text: '<p>Not all matches are equal. <code>vacation</code> appears in <b>1</b> chunk; <code>days</code> and <code>employees</code> appear in <b>3</b>. Matching a rare word tells you far more about the topic.</p>' +
          '<p>BM25 weights each term by its <span class="term">IDF</span>, computed from N = ' + N + ' chunks and the number of chunks containing the word, df:</p>' +
          '<div class="formula">IDF(w) = ln( (N − df + 0.5) / (df + 0.5) + 1 )</div>' +
          '<p>vacation: ln((6 − 1 + 0.5)/(1 + 0.5) + 1) = <b>' + f3(idf('vacation')) + '</b>. days: ln((6 − 3 + 0.5)/(3 + 0.5) + 1) = <b>' + f3(idf('days')) + '</b>. A vacation match is worth more than twice a days match.</p>',
        deeper: '<p>The +0.5 terms are smoothing so nothing divides by zero, and the +1 inside the log keeps IDF positive even for a word that is in more than half the chunks. That is the Lucene/Elasticsearch variant of BM25; textbooks show slightly different ones.</p>',
        scene: function (S) {
          var data = CH.map(function (c) { return QT.map(function (w) { return tf(c, w); }); });
          return [
            title('IDF: one weight per query term'),
            S.vector({ key: 'df', x: 330, y: 112, values: QT.map(df), cell: 86, cellH: 34, gap: 5, tone: 'neutral', label: 'df = chunks containing the word', colLabels: QT }),
            S.vector({ key: 'idf', x: 330, y: 196, values: QT.map(idf), cell: 86, cellH: 34, gap: 5, tone: 'purple', digits: 3, label: 'IDF', hl: { cells: [[0, 0]], tone: 'orange' } }),
            S.matrix({ key: 'tf', x: 330, y: 268, data: data, cell: 86, cellH: 30, gap: 5, tone: 'teal', rowLabels: CH.map(function (c) { return c.name; }), showShape: '6 × 4', hl: { cols: [0], tone: 'orange' }, label: 'tf' }),
            S.text({ key: 'idfn', x: 760, y: 214, anchor: 'left', text: '← rare word,\n   big weight', size: 13, tone: 'orange' })
          ];
        }
      },
      {
        chapter: 'BM25 keyword search',
        title: 'Step 4: the full BM25 formula',
        text: '<p>Each term contributes its IDF, scaled by how often it appears — but with two corrections:</p>' +
          '<div class="formula">score = Σ IDF(w) · tf·(k₁+1) / ( tf + k₁·(1 − b + b·len/avg_len) )</div>' +
          '<ul><li><b>Saturation (k₁ = ' + K1 + ').</b> A word appearing 10 times is not 10× better than once. The fraction flattens out as tf grows.</li>' +
          '<li><b>Length (b = ' + B + ').</b> Long chunks contain more words by accident, so they are penalised. Here avg_len = ' + AVG + ' words; the vacation chunk has ' + BY.vac.t.length + ', so it is slightly penalised.</li></ul>' +
          '<p>The four contributions for the vacation chunk are on the stage. They sum to <b>' + f3(BM.vac) + '</b>.</p>',
        deeper: '<p>With tf = 1 and len = 10 the fraction is 2.2 / (1 + 1.2·(0.25 + 0.75·10/7)) = ' + (2.2 / (1 + 1.2 * (0.25 + 0.75 * BY.vac.t.length / AVG))).toFixed(3) + '. Multiply by each IDF and add. For a 7-word chunk (exactly average) the fraction would be exactly 1.</p>',
        scene: function (S) {
          var parts = QT.map(function (w) { return termScore(BY.vac, w); });
          var out = [title('BM25 for the vacation chunk')];
          QT.forEach(function (w, i) {
            out.push(S.box({ key: 'p' + i, x: 110 + i * 205, y: 160, w: 170, h: 74, tone: i === 0 ? 'orange' : 'teal', mono: true, size: 14, text: w + '\n' + f3(idf(w)) + ' × ' + (parts[i] / idf(w)).toFixed(3) + '\n= ' + f3(parts[i]), label: 'IDF × tf-part' }));
            if (i) out.push(S.text({ key: 'plus' + i, x: 110 + i * 205 - 18, y: 197, anchor: 'center', text: '+', size: 22, bold: true, tone: 'muted' }));
          });
          out.push(S.box({ key: 'sum', x: 500, y: 300, anchor: 'top', w: 260, h: 56, tone: 'green', bold: true, size: 18, mono: true, text: 'BM25 = ' + f3(BM.vac) }));
          QT.forEach(function (w, i) { out.push(S.arrow({ key: 'pa' + i, from: 'p' + i + '@bottom', to: 'sum@top', tone: 'muted' })); });
          out.push(note('Same tf-part (' + (parts[0] / idf('vacation')).toFixed(3) + ') for all four, because every term appears once in the same chunk. The IDF is what makes "vacation" count most.', 410));
          return out;
        }
      },
      {
        chapter: 'BM25 keyword search',
        title: 'BM25 scores for all six chunks',
        text: '<p>Repeat that for every chunk. The <span class="c-green">vacation</span> chunk wins with ' + f3(BM.vac) + '.</p>' +
          '<p>But look at second place: the <span class="c-orange">laptop</span> chunk, ' + f3(BM.lap) + ', ahead of sick leave (' + f3(BM.sick) + '). It matched "new" and "employees", both fairly rare. BM25 has no idea that a laptop is not a kind of time off.</p>' +
          '<p>Holidays and expenses share no term with the question, so they score exactly <b>0</b> — keyword search does not return them at all.</p>' +
          '<div class="note scale">BM25 is from the 1990s and still runs inside Elasticsearch, OpenSearch and Lucene. It needs no GPU, no model and no training, and it indexes millions of documents in minutes.</div>',
        code: 'from rank_bm25 import BM25Okapi\n\ntokenized = [tokenize(c) for c in chunks]\nbm25 = BM25Okapi(tokenized, k1=1.2, b=0.75)\nscores = bm25.get_scores(tokenize(question))',
        codeTitle: 'BM25 in five lines',
        scene: function (S) {
          return [
            title('BM25(question, chunk)'),
            query(72),
            S.bars({ key: 'bbar', x: 150, y: 140, w: 700, h: 260, values: IDS.map(function (id) { return BM[id]; }), labels: IDS.map(function (id) { return BY[id].name; }), max: 3.6, tone: 'teal', hl: [0, 4], digits: 3, label: 'BM25 score (no upper limit)' }),
            note('Different scale from cosine: BM25 has no maximum, and 0 means "no shared words".', 470)
          ];
        }
      },
      {
        chapter: 'BM25 keyword search',
        title: 'Two rankings, side by side',
        text: '<p>Now we have two ranked lists for the same question. Both put <span class="c-green">vacation</span> first. After that they disagree:</p>' +
          '<ul><li><b>Dense</b> ranks sick leave 2nd, because it is <i>about</i> paid days off.</li>' +
          '<li><b>BM25</b> ranks laptop 2nd, because it <i>says</i> "new employees". It returns only 4 chunks; two score 0.</li></ul>' +
          '<p>Each list has information the other lacks. The question for the next chapter: how do you merge two lists whose scores are on completely different scales?</p>',
        scene: function (S) {
          return [
            title('Dense ranking vs keyword ranking'),
            query(64),
            header('hd', 150, 136, 'dense (cosine)', 'teal'),
            header('hb', 600, 136, 'BM25 (keywords)', 'teal'),
          ].concat(
            column('d.', D_ORDER, 150, 146, { score: function (id) { return f3(DENSE[id]); }, tone: function (id) { return id === 'vac' ? 'green' : id === 'sick' ? 'orange' : 'teal'; } }),
            column('b.', B_ORDER, 600, 146, { score: function (id) { return f3(BM[id]); }, tone: function (id) { return id === 'vac' ? 'green' : id === 'lap' ? 'orange' : 'teal'; } }),
            [S.text({ key: 'bz', x: 725, y: 146 + 4 * 46 + 10, anchor: 'top', text: 'holidays, expenses: score 0\n→ not returned', size: 13, tone: 'muted', cls: 'center' })]
          );
        }
      },

      /* ================= 3. hybrid fusion ================= */
      {
        chapter: 'Hybrid search & fusion',
        title: 'Why you cannot just add the scores',
        text: '<p>The obvious merge is "add the two scores". It does not work, because the scales are unrelated:</p>' +
          '<ul><li>Cosine lives between −1 and 1, and here everything is squeezed into ' + f3(DENSE.exp) + '–' + f3(DENSE.vac) + '.</li>' +
          '<li>BM25 has no ceiling. Here it runs 0–' + f3(BM.vac) + ', and with a different question or corpus it could be 0–30.</li></ul>' +
          '<p>Add them and BM25 swamps cosine: laptop gets ' + f3(DENSE.lap) + ' + ' + f3(BM.lap) + ' = <b>' + f3(DENSE.lap + BM.lap) + '</b>, sick leave gets ' + f3(DENSE.sick) + ' + ' + f3(BM.sick) + ' = <b>' + f3(DENSE.sick + BM.sick) + '</b>. The meaning signal barely counts.</p>',
        scene: function (S) {
          return [
            title('Raw scores live on different scales', 'neutral'),
            S.bars({ key: 'dbar', x: 90, y: 120, w: 380, h: 260, values: IDS.map(function (id) { return DENSE[id]; }), labels: IDS.map(function (id) { return SHORT[id]; }), max: 3.6, tone: 'teal', hl: [1, 4], digits: 2, label: 'cosine, drawn on the BM25 axis', barGap: 6, labelSize: 11 }),
            S.bars({ key: 'bbar', x: 530, y: 120, w: 380, h: 260, values: IDS.map(function (id) { return BM[id]; }), labels: IDS.map(function (id) { return SHORT[id]; }), max: 3.6, tone: 'teal', hl: [1, 4], digits: 2, label: 'BM25', barGap: 6, labelSize: 11 }),
            note('Same y-axis on both charts. The cosine difference that matters (sick ' + DENSE.sick.toFixed(2) + ' vs laptop ' + DENSE.lap.toFixed(2) + ') is tiny next to BM25\'s range.', 470)
          ];
        }
      },
      {
        chapter: 'Hybrid search & fusion',
        title: 'Reciprocal Rank Fusion: use ranks, not scores',
        text: '<p><span class="term">RRF</span> sidesteps the scale problem by ignoring scores completely. Each list only says <i>who came 1st, 2nd, 3rd</i>. A chunk earns points from every list it appears in:</p>' +
          '<div class="formula">RRF(chunk) = Σ over lists  1 / (k + rank)      k = 60</div>' +
          '<p>Rank 1 earns 1/61 = ' + f4(1 / 61) + ', rank 2 earns 1/62 = ' + f4(1 / 62) + ', and so on. A chunk missing from a list earns nothing from it.</p>' +
          '<p>The constant <b>k = 60</b> keeps the curve gentle, so being 1st instead of 2nd is a small bonus, while appearing in <i>both</i> lists is a big one.</p>' +
          '<div class="note analogy">Like merging two critics\' top-10 lists by "how high did each critic rank it" rather than comparing one critic\'s 4-star scale to the other\'s 100-point scale.</div>',
        deeper: '<p>k = 60 comes from the original 2009 RRF paper and is the default in Elasticsearch, OpenSearch, Weaviate and others. With k = 0 the formula would give rank 1 twice the points of rank 2 and one list\'s top hit would dominate.</p>',
        scene: function (S) {
          return [
            title('Only the rank numbers survive'),
            header('hd', 150, 136, 'dense rank', 'teal'),
            header('hb', 600, 136, 'BM25 rank', 'teal')
          ].concat(
            column('d.', D_ORDER, 150, 146, { score: function (id, i) { return '→ 1/' + (RRF_K + rankOf(D_ORDER, id)); } }),
            column('b.', B_ORDER, 600, 146, { score: function (id) { return '→ 1/' + (RRF_K + rankOf(B_ORDER, id)); } }),
            [S.text({ key: 'bz', x: 725, y: 146 + 4 * 46 + 10, anchor: 'top', text: 'holidays, expenses: not in list\n→ 0 points from BM25', size: 13, tone: 'muted', cls: 'center' })]
          );
        }
      },
      {
        chapter: 'Hybrid search & fusion',
        title: 'RRF, computed',
        text: '<p>Each row is one chunk: its rank in each list, and the RRF sum. Every number is <code>1/(60 + rank)</code> added up.</p>' +
          '<ul><li>vacation: 1/61 + 1/61 = <b>' + f4(RRF.vac) + '</b></li>' +
          '<li>sick leave: 1/62 + 1/63 = <b>' + f4(RRF.sick) + '</b></li>' +
          '<li>laptop: 1/65 + 1/62 = <b>' + f4(RRF.lap) + '</b></li>' +
          '<li>holidays: 1/63 + nothing = <b>' + f4(RRF.hol) + '</b></li></ul>' +
          '<p>Sick leave edges out laptop because it ranked high in the list that understood meaning <i>and</i> appeared in the keyword list too.</p>',
        scene: function (S) {
          var data = IDS.map(function (id) {
            var rd = rankOf(D_ORDER, id), rb = rankOf(B_ORDER, id);
            return [rd, rb || '—', rd ? '1/' + (RRF_K + rd) : '0', rb ? '1/' + (RRF_K + rb) : '0', f4(RRF[id])];
          });
          return [
            title('RRF = 1/(60 + dense rank) + 1/(60 + BM25 rank)'),
            S.matrix({ key: 'rrf', x: 250, y: 120, data: data, cell: 92, cellH: 40, gap: 5, tone: 'teal', rowLabels: IDS.map(function (id) { return BY[id].name; }), colLabels: ['dense rank', 'BM25 rank', 'dense pts', 'BM25 pts', 'RRF'], showShape: '6 chunks', hl: [{ cols: [4], tone: 'green' }, { rows: [1, 4], tone: 'orange' }] }),
            note('Orange rows: sick leave and laptop, the two chunks the lists disagreed about.', 470)
          ];
        }
      },
      {
        chapter: 'Hybrid search & fusion',
        title: 'The fused ranking',
        text: '<p>Sort by RRF and you get the <span class="term">hybrid search</span> result. The boxes flew in from their place in the dense list.</p>' +
          '<p><span class="c-green">Vacation</span> is first, by a clear margin, because it topped both lists. Sick leave is 2nd and laptop 3rd — the fused list keeps the dense list\'s sense of meaning but has pulled laptop up because the keywords matched.</p>' +
          '<p>Where hybrid really pays off is the blind-spot questions from step 2: for <i>"$50 rule"</i> BM25 drags the expenses chunk to the top; for <i>"PTO allowance"</i> dense carries the vacation chunk even though BM25 found nothing.</p>' +
          '<div class="note scale">Most vector databases now do this for you: Weaviate, Qdrant, Elasticsearch, OpenSearch, Pinecone and pgvector setups all offer a "hybrid" query mode, usually with RRF.</div>',
        scene: function (S) {
          return [
            title('Hybrid result: sorted by RRF'),
            query(64),
            header('hd', 150, 136, 'dense', 'muted'),
            header('hf', 600, 136, 'hybrid (RRF)', 'green')
          ].concat(
            column('d.', D_ORDER, 150, 146, { score: function (id) { return f3(DENSE[id]); }, dim: function () { return true; } }),
            column('f.', F_ORDER, 600, 146, { score: function (id) { return f4(RRF[id]); }, from: function (id) { return 'd.' + id; } })
          );
        }
      },
      {
        chapter: 'Hybrid search & fusion',
        title: 'Try it: weighted fusion',
        text: '<p>The other common way to fuse is a <b>weighted sum</b> of normalised scores. First squash each list to 0–1 (min-max normalisation: best = 1, worst = 0), then mix:</p>' +
          '<div class="formula">hybrid = α · dense_norm + (1 − α) · bm25_norm</div>' +
          '<p>Drag α. At <b>α = 1</b> it is pure dense search (sick leave 2nd). At <b>α = 0</b> it is pure BM25 (laptop 2nd). In between you can watch the second place change hands.</p>' +
          '<div class="note warn">Normalisation is per query, so a weak question with no good match still gets a chunk scored 1.0. RRF has the same blind spot. Neither tells you "nothing relevant was found" — a re-ranker score or a threshold does.</div>',
        scene: function (S, ctx) {
          var a = ctx.state.alpha == null ? 0.5 : ctx.state.alpha;
          function norm(m) {
            var v = IDS.map(function (id) { return m[id]; }), lo = Math.min.apply(null, v), hi = Math.max.apply(null, v), o = {};
            IDS.forEach(function (id) { o[id] = (m[id] - lo) / (hi - lo); });
            return o;
          }
          var dn = norm(DENSE), bn = norm(BM);
          var h = IDS.map(function (id) { return a * dn[id] + (1 - a) * bn[id]; });
          var second = h.map(function (v, i) { return [v, i]; }).sort(function (x, y) { return y[0] - x[0]; })[1][1];
          return [
            title('hybrid = α · dense + (1 − α) · BM25'),
            S.html({
              key: 'ui', x: 90, y: 110, w: 300, h: 80,
              html: '<div style="font-size:14px;font-weight:600;margin-bottom:6px">α = <span id="av">0.50</span></div>' +
                '<input id="as" type="range" min="0" max="1" step="0.05" value="0.5" style="width:100%">' +
                '<div style="font-size:12px;color:var(--muted);margin-top:3px">0 = keywords only · 1 = meaning only</div>'
            }),
            S.box({ key: 'second', x: 90, y: 230, w: 300, h: 60, tone: 'orange', size: 15, bold: true, text: '2nd place: ' + BY[IDS[second]].name, label: 'right now' }),
            S.bars({ key: 'hbar', x: 450, y: 110, w: 470, h: 300, values: h, labels: IDS.map(function (id) { return BY[id].name; }), max: 1, tone: 'teal', hl: second, digits: 2, label: 'normalised hybrid score', labelSize: 11.5 }),
            note('Production systems usually pick α ≈ 0.5–0.7 by measuring on an evaluation set — the subject of the next lesson.', 480)
          ];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var s = el.querySelector('#as'), out = el.querySelector('#av');
          if (!s) return;
          var a = ctx.state.alpha == null ? 0.5 : ctx.state.alpha;
          s.value = String(a); out.textContent = a.toFixed(2);
          function on() { ctx.state.alpha = parseFloat(s.value); out.textContent = ctx.state.alpha.toFixed(2); ctx.refresh(); }
          s.addEventListener('input', on);
          return function () { s.removeEventListener('input', on); };
        }
      },

      /* ================= 4. re-ranking ================= */
      {
        chapter: 'Re-ranking',
        title: 'A bi-encoder reads separately',
        text: '<p>Recall how dense retrieval works. The embedding model is a <span class="term">bi-encoder</span>: it reads the <span class="c-accent">question</span> on its own, and reads each <span class="c-teal">chunk</span> on its own, producing one vector each. Only <i>afterwards</i> are the two vectors compared.</p>' +
          '<p>That design is what makes it fast: chunk vectors are computed once, at indexing time, and stored. A query costs one encoder pass plus cheap dot products.</p>' +
          '<p>The price: the question and the chunk never "see" each other. Everything about the chunk has to be crammed into one vector before anyone knows what will be asked.</p>',
        scene: function (S) {
          return [
            title('Bi-encoder: two separate passes, then cosine'),
            S.token({ key: 'ceq', x: 230, y: 120, anchor: 'top', text: 'vacation days for new employees?', tone: 'accent', size: 14 }),
            S.token({ key: 'cec', x: 770, y: 120, anchor: 'top', text: 'New employees receive 20 days…', tone: 'teal', size: 14 }),
            S.box({ key: 'enc1', x: 230, y: 210, anchor: 'top', w: 200, h: 64, tone: 'purple', bold: true, size: 15, text: 'encoder', sub: 'at query time' }),
            S.box({ key: 'enc2', x: 770, y: 210, anchor: 'top', w: 200, h: 64, tone: 'purple', bold: true, size: 15, text: 'encoder', sub: 'once, at index time' }),
            S.vector({ key: 'qv', x: 230, y: 340, anchor: 'top', values: QE, cell: 52, cellH: 34, tone: 'accent', digits: 2, showShape: '1 × 3' }),
            S.vector({ key: 'cv', x: 770, y: 340, anchor: 'top', values: BY.vac.e, cell: 52, cellH: 34, tone: 'teal', digits: 2, showShape: '1 × 3' }),
            S.box({ key: 'cosb', x: 500, y: 430, anchor: 'top', w: 220, h: 50, tone: 'green', mono: true, bold: true, size: 15, text: 'cosine = ' + f3(DENSE.vac) }),
            S.arrow({ key: 'e1a', from: 'ceq', to: 'enc1', tone: 'accent' }),
            S.arrow({ key: 'e2a', from: 'cec', to: 'enc2', tone: 'teal' }),
            S.arrow({ key: 'e1b', from: 'enc1', to: 'qv', tone: 'accent' }),
            S.arrow({ key: 'e2b', from: 'enc2', to: 'cv', tone: 'teal' }),
            S.arrow({ key: 'e1c', from: 'qv@bottom', to: 'cosb@left', tone: 'muted' }),
            S.arrow({ key: 'e2c', from: 'cv@bottom', to: 'cosb@right', tone: 'muted' })
          ];
        }
      },
      {
        chapter: 'Re-ranking',
        title: 'A cross-encoder reads them together',
        text: '<p>A <span class="term">cross-encoder</span> takes the question and one chunk <b>glued together</b> as a single input — <code>[question] [SEP] [chunk]</code> — and runs one transformer over the pair. Out comes a single number: how relevant is this chunk to this question?</p>' +
          '<p>Because it is one sequence, self-attention (lesson 2.5) lets every question token attend to every chunk token. "vacation" in the question can look straight at "vacation" and "20 days" in the chunk. That is far more accurate than comparing two pre-made summaries.</p>' +
          '<p>For this pair it outputs <b>' + CE.vac.toFixed(2) + '</b>.</p>',
        deeper: '<p>Popular open re-rankers: <code>cross-encoder/ms-marco-MiniLM-L-6-v2</code>, the BGE and mxbai rerankers. Hosted: Cohere Rerank, Voyage rerank, Jina reranker. They are trained on (question, relevant passage, irrelevant passage) triples. The output is usually a logit; a sigmoid turns it into the 0–1 score shown here.</p>',
        scene: function (S) {
          return [
            title('Cross-encoder: one pass over the pair'),
            S.token({ key: 'ceq', x: 285, y: 140, anchor: 'top', text: 'vacation days for new employees?', tone: 'accent', size: 14 }),
            S.token({ key: 'sep', x: 500, y: 140, anchor: 'top', text: '[SEP]', tone: 'muted', size: 14 }),
            S.token({ key: 'cec', x: 715, y: 140, anchor: 'top', text: 'New employees receive 20 days…', tone: 'teal', size: 14 }),
            S.region({ key: 'pair', x: 110, y: 120, w: 780, h: 70, title: 'one input sequence', tone: 'neutral' }),
            S.box({ key: 'enc1', x: 500, y: 250, anchor: 'top', w: 420, h: 80, tone: 'purple', bold: true, size: 16, text: 'cross-encoder (transformer)\nevery token attends to every token' }),
            S.box({ key: 'cosb', x: 500, y: 400, anchor: 'top', w: 220, h: 50, tone: 'green', mono: true, bold: true, size: 15, text: 'relevance = ' + CE.vac.toFixed(2) }),
            S.arrow({ key: 'e1a', from: 'pair', to: 'enc1', tone: 'muted', flow: true }),
            S.arrow({ key: 'e1b', from: 'enc1', to: 'cosb', tone: 'green' }),
            note('No vectors to store: the score only exists for this exact (question, chunk) pair.', 500)
          ];
        }
      },
      {
        chapter: 'Re-ranking',
        title: 'Why not use it for everything?',
        text: '<p>If the cross-encoder is more accurate, why not score every chunk with it?</p>' +
          '<p>Because <b>nothing can be precomputed</b>. Its output depends on the question, so every query needs one full transformer pass <i>per chunk</i>. With 1,000,000 chunks that is 1,000,000 forward passes for one question.</p>' +
          '<p>The bi-encoder does 1 forward pass per question and then an approximate nearest-neighbour lookup (lesson 3.4) that touches a tiny fraction of the index.</p>' +
          '<div class="note key">Use the cheap model to find a shortlist, and the expensive model to order the shortlist. That is the retrieve-then-re-rank pattern.</div>',
        scene: function (S) {
          return [
            title('Cost per question, 1,000,000 chunks'),
            S.box({ key: 'cb', x: 120, y: 140, w: 340, h: 120, tone: 'teal', size: 15, text: 'bi-encoder\n\n1 forward pass (the question)\n+ ANN lookup over stored vectors', bold: false, label: 'retrieval' }),
            S.box({ key: 'cc', x: 540, y: 140, w: 340, h: 120, tone: 'red', size: 15, text: 'cross-encoder\n\n1,000,000 forward passes\n(one per question–chunk pair)', label: 'if used on everything' }),
            S.box({ key: 'cd', x: 540, y: 330, w: 340, h: 90, tone: 'green', size: 15, text: 'cross-encoder on the top 50 only\n\n50 forward passes', label: 'what we actually do' }),
            S.arrow({ key: 'cca', from: 'cc', to: 'cd', tone: 'green', label: 'shortlist first', labelDx: 70 }),
            note('A small re-ranker scores 50 pairs on a GPU in tens of milliseconds — affordable. A million would take minutes.', 470, 760)
          ];
        }
      },
      {
        chapter: 'Re-ranking',
        title: 'The retrieval funnel',
        text: '<p>Put together, retrieval becomes a <b>funnel</b>. Each stage is more expensive per chunk than the last, so each one looks at fewer chunks:</p>' +
          '<ol><li>Hybrid search over the whole index → a generous shortlist (real: 20–100; toy: <b>5</b>).</li>' +
          '<li>Cross-encoder <span class="term">re-ranking</span> of only the shortlist.</li>' +
          '<li>Keep the best few for the prompt (real: 3–10; toy: <b>3</b>).</li></ol>' +
          '<p>Retrieving wide first matters: the re-ranker can only promote chunks that made the shortlist. Chunks below the cut are gone for good.</p>',
        scene: function (S) {
          var lv = [
            { k: 'fn0', w: 820, t: 'index: all chunks  (toy 6 · real 1,000,000)', tone: 'teal' },
            { k: 'fn1', w: 600, t: 'hybrid search → top 5  (real 50)', tone: 'teal' },
            { k: 'fn2', w: 400, t: 're-rank 5 pairs  (real 50)', tone: 'purple' },
            { k: 'fn3', w: 240, t: 'top 3 → prompt', tone: 'green' }
          ];
          var out = [title('Wide and cheap → narrow and expensive')];
          lv.forEach(function (l, i) {
            out.push(S.box({ key: l.k, x: 500, y: 110 + i * 100, anchor: 'top', w: l.w, h: 60, tone: l.tone, bold: true, size: 15, text: l.t }));
            if (i) out.push(S.arrow({ key: 'fa' + i, from: lv[i - 1].k, to: l.k, tone: 'muted', flow: true }));
          });
          return out;
        }
      },
      {
        chapter: 'Re-ranking',
        title: 'Score the shortlist',
        text: '<p>Here is the hybrid top-5 from chapter 3. The cross-encoder now reads the question together with each of these five chunks, one pair at a time, and writes a relevance score next to it.</p>' +
          '<p>Notice how much more decisive it is than the first-stage scores: <span class="c-green">vacation ' + CE.vac.toFixed(2) + '</span>, everything else ≤ ' + CE.sick.toFixed(2) + '. It actually read "20 days of paid vacation" next to "how many vacation days".</p>' +
          '<p>Expenses was 6th, below the cut, so it is never scored.</p>' +
          '<div class="note">The re-ranker scores are toy outputs chosen to look like a real model\'s; the ranks above them are computed from the BM25 and cosine numbers.</div>',
        scene: function (S) {
          var out = [title('Cross-encoder scores for the 5 shortlisted chunks'), query(64), header('hf', 150, 136, 'hybrid top 5', 'teal')];
          out = out.concat(column('f.', TOP5, 150, 146, { score: function (id) { return f4(RRF[id]); } }));
          TOP5.forEach(function (id, i) {
            out.push(S.token({ key: 'ce.' + id, x: 470, y: 146 + i * 46 + 18, anchor: 'center', text: CE[id].toFixed(2), tone: id === 'vac' ? 'green' : 'purple', size: 15, bold: true, delay: i * 120 }));
            out.push(S.arrow({ key: 'cea' + id, from: 'f.' + id, to: 'ce.' + id, tone: 'purple', gap: 6 }));
          });
          out.push(S.box({ key: 'enc1', x: 640, y: 210, w: 260, h: 80, tone: 'purple', bold: true, size: 15, text: 'cross-encoder\n5 pairs scored' }));
          out.push(S.arrow({ key: 'cea.q', from: 'q', to: 'enc1@top', tone: 'accent', dashed: true, label: 'paired with each chunk', labelDx: 80 }));
          out.push(S.text({ key: 'cut', x: 150, y: 146 + 5 * 46 + 6, text: '— cut — expenses (6th) never reaches the re-ranker', size: 13, tone: 'muted' }));
          return out;
        }
      },
      {
        chapter: 'Re-ranking',
        title: 'Re-ordered, then cut to top 3',
        text: '<p>Sort by the re-ranker\'s score. The same boxes slide into their new positions. <span class="c-green">Vacation</span> and sick leave stay 1st and 2nd, but <b>laptop falls from 3rd to 4th</b>: the cross-encoder read it and saw that it is about equipment, not time off — the "new employees" keyword match that BM25 rewarded no longer helps. Holidays, which <i>is</i> about days off, climbs from 5th to 3rd.</p>' +
          '<p>The top 3 go to the prompt. On real data re-ranking is often the single biggest quality jump, routinely pulling the right chunk from 15th to 1st.</p>' +
          '<p>The score is also <b>meaningful on its own</b>: you can drop anything under, say, 0.2. A chunk at 0.05 is not worth showing the LLM, even if it is in the top 3.</p>',
        scene: function (S) {
          var out = [title('Sorted by re-ranker score'), query(64)];
          out = out.concat(column('f.', R_ORDER, 150, 146, {
            score: function (id) { return CE[id].toFixed(2); },
            tone: function (id, i) { return i < 3 ? (id === 'vac' ? 'green' : 'teal') : 'muted'; },
            dim: function (id, i) { return i >= 3; }
          }));
          out.push(S.region({ key: 'top3', x: 130, y: 132, w: 290, h: 150, title: 'top 3 → prompt', tone: 'green' }));
          out.push(S.box({ key: 'llm', x: 640, y: 170, w: 240, h: 80, tone: 'green', bold: true, size: 15, text: 'LLM\n"20 days per year"' }));
          out.push(S.arrow({ key: 'tla', from: 'top3', to: 'llm', tone: 'green', flow: true }));
          out.push(S.text({ key: 'cut', x: 150, y: 146 + 5 * 46 + 6, text: 'below a 0.2 threshold anyway → dropped', size: 13, tone: 'muted' }));
          return out;
        }
      },

      /* ================= 5. query rewriting ================= */
      {
        chapter: 'Rewriting the query',
        title: 'Follow-up questions break retrieval',
        text: '<p>Real users chat. After asking about vacation, the next message is often a fragment like <i>"' + FOLLOW + '"</i>.</p>' +
          '<p>A human knows this means "how many vacation days do part-time staff get?". The retriever only sees the fragment. After stopwords its terms are <code>' + FOLLOW_T.join(', ') + '</code>, and the only one any chunk contains is "staff" — so BM25\'s top hit is the <span class="c-red">' + BY[FOLLOW_TOP].name + '</span> chunk (score ' + f3(FOLLOW_BM[FOLLOW_TOP]) + '). Nothing about vacation at all.</p>' +
          '<div class="note warn">The question the user asked is not the query you should search with. The search engine has no memory of the conversation — only the LLM does.</div>',
        scene: function (S) {
          return [
            title('The retriever only sees the last message'),
            S.box({ key: 'm1', x: 90, y: 110, w: 420, h: 46, tone: 'accent', size: 14, text: 'user: ' + Q }),
            S.box({ key: 'm2', x: 330, y: 172, w: 520, h: 46, tone: 'green', size: 14, text: 'assistant: New employees get 20 days of paid vacation a year.' }),
            S.box({ key: 'm3', x: 90, y: 234, w: 420, h: 46, tone: 'accent', size: 14, text: 'user: ' + FOLLOW, glow: true }),
            S.box({ key: 'ret', x: 90, y: 360, w: 300, h: 60, tone: 'neutral', bold: true, size: 15, text: 'retriever\nsearch("' + FOLLOW + '")' }),
            S.box({ key: 'bad', x: 550, y: 360, w: 330, h: 60, tone: 'red', size: 14, text: 'top hit: ' + BY[FOLLOW_TOP].name + '\n"' + BY[FOLLOW_TOP].text.slice(0, 34) + '…"' }),
            S.arrow({ key: 'ra1', from: 'm3', to: 'ret', tone: 'accent' }),
            S.arrow({ key: 'ra2', from: 'ret', to: 'bad', tone: 'red' })
          ];
        }
      },
      {
        chapter: 'Rewriting the query',
        title: 'Let an LLM write the search query',
        text: '<p><span class="term">Query rewriting</span> puts a small, cheap LLM call <i>before</i> retrieval. It gets the conversation history and the latest message, and is asked for one thing: a standalone search query.</p>' +
          '<p>It returns <i>"How many vacation days do part-time employees get?"</i>. That query contains "vacation", "days" and "employees", so both BM25 and dense search find the vacation chunk again.</p>' +
          '<p>The user still sees their own message; only the retriever sees the rewrite.</p>',
        code: 'REWRITE = """Given the conversation and a follow-up message,\nwrite ONE standalone search query. Output only the query.\n\nConversation:\n{history}\n\nFollow-up: {message}"""\n\nsearch_query = llm(REWRITE.format(history=h, message=msg))',
        codeTitle: 'condense-question prompt',
        scene: function (S) {
          return [
            title('History + follow-up → standalone query'),
            S.box({ key: 'm1', x: 60, y: 110, w: 360, h: 40, tone: 'accent', size: 13, text: 'user: ' + Q, dim: true }),
            S.box({ key: 'm2', x: 60, y: 160, w: 360, h: 40, tone: 'green', size: 13, text: 'assistant: … 20 days of paid vacation …', dim: true }),
            S.box({ key: 'm3', x: 60, y: 210, w: 360, h: 40, tone: 'accent', size: 13, text: 'user: ' + FOLLOW }),
            S.region({ key: 'hist', x: 45, y: 95, w: 390, h: 170, title: 'history', tone: 'accent' }),
            S.box({ key: 'rw', x: 520, y: 140, w: 200, h: 80, tone: 'purple', bold: true, size: 15, text: 'LLM\n(rewriter)' }),
            S.box({ key: 'ret', x: 90, y: 360, w: 300, h: 60, tone: 'neutral', bold: true, size: 14, text: 'retriever' }),
            S.token({ key: 'rq', x: 640, y: 300, anchor: 'top', text: 'How many vacation days do part-time employees get?', tone: 'accent', size: 14, glow: true }),
            S.box({ key: 'bad', x: 550, y: 380, w: 330, h: 60, tone: 'green', size: 14, text: 'top hit: vacation\n"New employees receive 20 days…"' }),
            S.arrow({ key: 'ra0', from: 'hist', to: 'rw', tone: 'muted' }),
            S.arrow({ key: 'ra3', from: 'rw', to: 'rq', tone: 'purple' }),
            S.arrow({ key: 'ra1', from: 'rq', to: 'ret', tone: 'accent' }),
            S.arrow({ key: 'ra2', from: 'ret', to: 'bad', tone: 'green' })
          ];
        }
      },
      {
        chapter: 'Rewriting the query',
        title: 'Multi-query: ask several ways',
        text: '<p>One phrasing can be unlucky. <span class="term">Multi-query</span> retrieval asks the LLM for several rephrasings, searches with each, and merges the lists — with RRF, exactly like the hybrid merge in chapter 3.</p>' +
          '<p>Each phrasing shakes loose different chunks: "PTO" might match a glossary page, "annual leave" a section a different author wrote. Chunks that show up for <b>every</b> phrasing float to the top of the fused list.</p>' +
          '<p>Cost: one LLM call plus three searches instead of one. Searches are cheap; the LLM call is the latency you will notice.</p>',
        scene: function (S) {
          var vs = ['vacation days for new hires', 'annual paid leave, first year', 'PTO allowance for new employees'];
          var out = [title('One question → three queries → one fused list'), query(70, { size: 14 })];
          out.push(S.box({ key: 'rw', x: 500, y: 120, anchor: 'top', w: 200, h: 50, tone: 'purple', bold: true, size: 14, text: 'LLM: 3 rephrasings' }));
          out.push(S.arrow({ key: 'mqa', from: 'q', to: 'rw', tone: 'accent' }));
          vs.forEach(function (v, i) {
            var x = 190 + i * 310;
            out.push(S.token({ key: 'mq' + i, x: x, y: 220, anchor: 'top', text: v, tone: 'accent', size: 13 }));
            out.push(S.arrow({ key: 'mqb' + i, from: 'rw', to: 'mq' + i, tone: 'purple' }));
            out.push(S.box({ key: 'ml' + i, x: x, y: 290, anchor: 'top', w: 200, h: 70, tone: 'teal', size: 13, mono: true, text: i === 2 ? '1. vacation\n2. sick leave' : i === 1 ? '1. vacation\n2. holidays' : '1. vacation\n2. laptop' }));
            out.push(S.arrow({ key: 'mqc' + i, from: 'mq' + i, to: 'ml' + i, tone: 'muted' }));
          });
          out.push(S.box({ key: 'mf', x: 500, y: 430, anchor: 'top', w: 260, h: 56, tone: 'green', bold: true, size: 14, text: 'RRF → vacation first\n(it is 1st in all three)' }));
          for (var i = 0; i < 3; i++) out.push(S.arrow({ key: 'mqd' + i, from: 'ml' + i + '@bottom', to: 'mf@top', tone: 'muted' }));
          return out;
        }
      },
      {
        chapter: 'Rewriting the query',
        title: 'HyDE: search with a fake answer',
        text: '<p>A question and its answer are different <i>kinds</i> of text. "How many vacation days…?" is short and interrogative; the chunk is a declarative statement of policy. Their embeddings land in slightly different places.</p>' +
          '<p><span class="term">HyDE</span> asks the LLM to <b>write a plausible answer first</b> — without retrieval — and embeds that instead of the question:</p>' +
          '<p><i>"' + HYDE + '"</i></p>' +
          '<p>That fake answer is <span class="c-red">wrong</span> (15, not 20) — and that is fine. It is never shown to the user. It is only used as a search probe, because it is <i>shaped</i> like the chunk we want.</p>',
        scene: function (S) {
          return [
            title('Question → hypothetical answer → embedding → search'),
            query(80, { size: 14 }),
            S.box({ key: 'rw', x: 500, y: 140, anchor: 'top', w: 220, h: 50, tone: 'purple', bold: true, size: 14, text: 'LLM, no retrieval' }),
            S.box({ key: 'hy', x: 500, y: 240, anchor: 'top', w: 560, h: 50, tone: 'orange', size: 14, text: '"' + HYDE + '"', label: 'hypothetical document (never shown to the user)' }),
            S.box({ key: 'enc1', x: 500, y: 340, anchor: 'top', w: 220, h: 50, tone: 'purple', bold: true, size: 14, text: 'embedding model' }),
            S.box({ key: 'ret', x: 500, y: 440, anchor: 'top', w: 300, h: 50, tone: 'teal', bold: true, size: 14, text: 'vector search with this vector' }),
            S.arrow({ key: 'h1', from: 'q', to: 'rw', tone: 'accent' }),
            S.arrow({ key: 'h2', from: 'rw', to: 'hy', tone: 'purple' }),
            S.arrow({ key: 'h3', from: 'hy', to: 'enc1', tone: 'orange' }),
            S.arrow({ key: 'h4', from: 'enc1', to: 'ret', tone: 'teal', flow: true })
          ];
        }
      },
      {
        chapter: 'Rewriting the query',
        title: 'HyDE, in numbers',
        text: '<p>Compare the two search vectors against the top two chunks.</p>' +
          '<ul><li>Question vector: vacation ' + f3(HY.qv) + ', sick leave ' + f3(HY.qs) + ' → gap <b>' + f3(HY.qv - HY.qs) + '</b>.</li>' +
          '<li>HyDE vector: vacation ' + f3(HY.hv) + ', sick leave ' + f3(HY.hs) + ' → gap <b>' + f3(HY.hv - HY.hs) + '</b>.</li></ul>' +
          '<p>The right chunk was already first, but the margin is now about ' + Math.round((HY.hv - HY.hs) / (HY.qv - HY.qs)) + '× wider. On harder questions that margin is the difference between rank 1 and rank 6.</p>' +
          '<div class="note warn">HyDE can hurt when the LLM knows nothing about the topic (internal product names, new policies) and invents an answer about something else. Measure it before keeping it.</div>',
        scene: function (S) {
          return [
            title('The fake answer separates the right chunk better'),
            S.vector({ key: 'qv', x: 120, y: 140, values: QE, cell: 56, cellH: 36, tone: 'accent', digits: 2, label: 'question vector', showShape: '1 × 3' }),
            S.vector({ key: 'hv', x: 120, y: 290, values: HE, cell: 56, cellH: 36, tone: 'orange', digits: 2, label: 'HyDE vector', showShape: '1 × 3' }),
            S.bars({ key: 'hq', x: 480, y: 110, w: 180, h: 150, values: [HY.qv, HY.qs], labels: ['vacation', 'sick'], max: 1, tone: 'teal', hl: 0, hlTone: 'green', digits: 3, label: 'cos with question' }),
            S.bars({ key: 'hh', x: 720, y: 110, w: 180, h: 150, values: [HY.hv, HY.hs], labels: ['vacation', 'sick'], max: 1, tone: 'teal', hl: 0, hlTone: 'green', digits: 3, label: 'cos with HyDE' }),
            S.box({ key: 'g1', x: 570, y: 330, anchor: 'top', w: 180, h: 46, tone: 'neutral', mono: true, size: 15, text: 'gap ' + f3(HY.qv - HY.qs) }),
            S.box({ key: 'g2', x: 810, y: 330, anchor: 'top', w: 180, h: 46, tone: 'green', mono: true, bold: true, size: 15, text: 'gap ' + f3(HY.hv - HY.hs) }),
            note('The vacation chunk is [' + BY.vac.e.join(', ') + ']. The HyDE vector [' + HE.join(', ') + '] points almost exactly the same way.', 470)
          ];
        }
      },

      /* ================= 6. metadata filters ================= */
      {
        chapter: 'Metadata filters',
        title: 'The right-looking chunk from the wrong file',
        text: '<p>Suppose last year\'s handbook was never removed from the index. It contains: <i>"' + OLD.text + '"</i></p>' +
          '<p>To every search method this chunk is <b>excellent</b> — same words, same meaning. Its cosine, ' + f3(DENSE.old) + ', is actually <i>higher</i> than the current chunk\'s ' + f3(DENSE.vac) + ', so it ranks <span class="c-red">1st</span>. A re-ranker would love it too.</p>' +
          '<p>The LLM will then confidently answer "15 days". Nothing about relevance can fix this, because the chunk <i>is</i> relevant. It is just out of date.</p>',
        scene: function (S) {
          return [title('Dense search over 7 chunks, including handbook-2022.pdf', 'neutral'), query(64), header('hd', 150, 136, 'dense top 4', 'teal')]
            .concat(column('m.', D7.slice(0, 4), 150, 146, { score: function (id) { return f3(DENSE[id]); }, tone: function (id) { return id === 'old' ? 'red' : id === 'vac' ? 'green' : 'teal'; }, glow: function (id) { return id === 'old'; } }), [
              S.doc({ key: 'oldf', x: 640, y: 150, w: 240, h: 110, icon: '📄', title: 'handbook-2022.pdf', lines: ['New employees receive', '15 days of paid', 'vacation per year.'], tone: 'red', sub: 'superseded, but still indexed' }),
              S.arrow({ key: 'olda', from: 'oldf@left', to: 'm.old@right', tone: 'red' }),
              note('The stale chunk wins by ' + f4(DENSE.old - DENSE.vac) + '. Tiny margin, wrong answer.', 400)
            ]);
        }
      },
      {
        chapter: 'Metadata filters',
        title: 'Store facts about each chunk',
        text: '<p>The fix is to store <span class="term">metadata</span> next to every chunk vector at indexing time — structured fields copied from the document it came from: source file, year, status, department, who may read it.</p>' +
          '<p>These are not embedded. They are plain fields the database can filter on exactly, like a <code>WHERE</code> clause in SQL.</p>' +
          '<p>The chunking lesson (3.2) is where you attach them: every chunk inherits its parent document\'s metadata.</p>',
        code: 'index.add(\n    id="hb2025-p2-c1",\n    vector=embed(text),\n    text=text,\n    metadata={"source": "handbook.pdf", "page": 2,\n              "year": 2025, "status": "current",\n              "dept": "all"},\n)',
        codeTitle: 'metadata travels with the vector',
        scene: function (S) {
          var show = ['old', 'vac', 'sick'];
          var out = [title('Each chunk carries structured fields')];
          show.forEach(function (id, i) {
            var m = META[id];
            out.push(S.doc({ key: 'md.' + id, x: 90 + i * 290, y: 130, w: 240, h: 170, lineSize: 12, icon: '🧩', title: BY[id].name, tone: id === 'old' ? 'red' : 'teal',
              lines: ['source: ' + BY[id].src, 'year:   ' + m.year, 'status: ' + m.status, 'dept:   all', '', 'vector: [' + BY[id].e.join(', ') + ']'] }));
          });
          out.push(note('The text and vector say what a chunk is about. The metadata says whether it should be allowed in the answer at all.', 420));
          return out;
        }
      },
      {
        chapter: 'Metadata filters',
        title: 'Filter, then rank',
        text: '<p>Now the search carries a filter: <code>status == "current"</code>. The 2022 chunk is excluded before scoring, so it cannot win no matter how similar it is.</p>' +
          '<p>The current vacation chunk is back on top, and the boxes that stay just move up a place.</p>' +
          '<p>Common filters in real systems:</p>' +
          '<ul><li><b>Freshness:</b> latest version only, or <code>year ≥ 2024</code>.</li>' +
          '<li><b>Scope:</b> only the product or country the user asked about.</li>' +
          '<li><b>Permissions:</b> only documents this user may read. This one is a security requirement, not a quality tweak.</li></ul>',
        deeper: '<p>Where do filter values come from? Fixed ones (status, permissions) come from your app. Others can be extracted from the question by an LLM — "vacation policy in Germany" → <code>{"country": "DE"}</code>. LangChain calls this a self-query retriever.</p>',
        scene: function (S) {
          return [title('search(question, filter: status == "current")'), query(64),
            S.box({ key: 'flt', x: 640, y: 150, w: 240, h: 56, tone: 'yellow', mono: true, size: 14, bold: true, text: 'WHERE status = "current"' }),
            header('hd', 150, 136, 'dense top 4, filtered', 'teal')]
            .concat(column('m.', D_CUR.slice(0, 4), 150, 146, { score: function (id) { return f3(DENSE[id]); } }), [
              S.doc({ key: 'oldf', x: 640, y: 260, w: 240, h: 150, icon: '📄', title: 'handbook-2022.pdf', lines: ['status: archived'], tone: 'red', dim: true, sub: 'excluded by the filter' }),
              S.arrow({ key: 'olda', from: 'flt', to: 'oldf', tone: 'red', dashed: true, label: 'blocked', labelDx: 34 })
            ]);
        }
      },
      {
        chapter: 'Metadata filters',
        title: 'Pre-filter vs post-filter',
        text: '<p><i>When</i> you filter matters. Ask for k = 3:</p>' +
          '<ul><li><span class="term">post-filtering</span>: search first, get the top 3 (old, vacation, sick), then drop disallowed ones → only <b>2</b> results left. If 3 stale chunks had made the top 3, you would get <b>none</b>.</li>' +
          '<li><span class="term">pre-filtering</span>: restrict the search to allowed chunks, then take the top 3 → always <b>3</b> results (vacation, sick, holidays).</li></ul>' +
          '<div class="note warn">Post-filtering is what you get if you filter in your own code after calling the vector database. With strict filters (one user\'s files out of millions), it often returns nothing. Use the database\'s built-in filter, which applies it during the search.</div>',
        scene: function (S) {
          var post = D7.slice(0, 3);
          return [title('k = 3, filter: status == "current"'),
            header('hp', 120, 136, 'post-filter: top 3, then filter', 'orange', 330),
            header('hq', 560, 136, 'pre-filter: filter, then top 3', 'green', 330)]
            .concat(
              column('p.', post, 160, 146, { score: function (id) { return id === 'old' ? '✗' : '✓'; }, tone: function (id) { return id === 'old' ? 'red' : 'teal'; }, dim: function (id) { return id === 'old'; } }),
              column('m.', D_CUR.slice(0, 3), 600, 146, { score: function () { return '✓'; } }),
              [S.box({ key: 'pr', x: 160, y: 300, w: 250, h: 50, tone: 'orange', bold: true, size: 15, text: '2 results' }),
                S.box({ key: 'qr', x: 600, y: 300, w: 250, h: 50, tone: 'green', bold: true, size: 15, text: '3 results' }),
                note('Same index, same filter, same k. Only the order of operations differs.', 420)]
            );
        }
      },

      /* ================= 7. together ================= */
      {
        chapter: 'All together',
        title: 'The full advanced retriever',
        text: '<p>Here is the roadmap from step 3 again, now with every piece explained. For our follow-up question, data flows left to right:</p>' +
          '<ol><li><span class="c-purple">Rewrite</span> "' + FOLLOW + '" into a standalone query.</li>' +
          '<li><span class="c-teal">Hybrid search</span>: BM25 and dense in parallel, fused with RRF, top 50.</li>' +
          '<li><b>Filters</b> applied inside both searches (current documents, this user\'s permissions).</li>' +
          '<li><span class="c-purple">Re-rank</span> the 50 with a cross-encoder, keep the top 5 above a threshold.</li>' +
          '<li>The <span class="c-green">LLM</span> answers from those chunks, with citations, as in lesson 3.5.</li></ol>' +
          '<div class="note key">Every stage only exists to fix a failure you can measure. Next lesson: how to measure them, so you know which stages earn their latency.</div>',
        scene: function (S) {
          return [title('Rewrite → hybrid + filters → re-rank → generate')].concat(roadmap(null, true), [
            S.token({ key: 'q', x: 140, y: 170, anchor: 'top', text: FOLLOW, tone: 'accent', size: 14 }),
            S.arrow({ key: 'rm.in', from: 'q', to: 'rm.rw', tone: 'accent' }),
            S.text({ key: 'c1', x: 140, y: 345, anchor: 'top', text: '1 LLM call', size: 13, tone: 'muted' }),
            S.text({ key: 'c2', x: 320, y: 345, anchor: 'top', text: '2 searches\n+ RRF → 50', size: 13, tone: 'muted', cls: 'center' }),
            S.text({ key: 'c3', x: 500, y: 345, anchor: 'top', text: 'inside the\nsearches', size: 13, tone: 'muted', cls: 'center' }),
            S.text({ key: 'c4', x: 680, y: 345, anchor: 'top', text: '50 pairs\n→ top 5', size: 13, tone: 'muted', cls: 'center' }),
            S.text({ key: 'c5', x: 860, y: 345, anchor: 'top', text: 'grounded\nanswer', size: 13, tone: 'muted', cls: 'center' }),
            note('Typical added latency: rewrite 200–500 ms, hybrid search 20–50 ms, re-rank 50–150 ms.', 470)
          ]);
        }
      },
      {
        chapter: 'All together',
        title: 'The same pipeline in code',
        text: '<p>This is the whole lesson in about 20 lines of Python. Each block maps to one chapter:</p>' +
          '<ul><li>line 5: query rewriting (the highlighted line)</li><li>lines 6–8: the metadata filter, passed <i>into</i> both the dense and the BM25 search (pre-filtering)</li><li>lines 11–15: reciprocal rank fusion, k = 60</li><li>lines 17–20: cross-encoder re-ranking and the 0.2 threshold</li></ul>' +
          '<div class="note scale">Frameworks wrap all of this — LangChain\'s <code>EnsembleRetriever</code> + <code>ContextualCompressionRetriever</code>, LlamaIndex\'s <code>QueryFusionRetriever</code> + rerank postprocessors — but underneath it is exactly these steps.</div>',
        scene: function (S) {
          return [
            title('advanced_retrieve()'),
            S.code({
              key: 'code', x: 500, y: 70, anchor: 'top', w: 760, title: 'rag/retrieve.py', lang: 'py', hl: [5],
              code: 'from sentence_transformers import CrossEncoder\nreranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")\n\ndef advanced_retrieve(history, message, user, k=5):\n    query = llm(REWRITE.format(history=history, message=message))\n    flt = {"status": "current", "allowed": user.groups}\n    dense = vector_db.search(embed(query), top_k=50, filter=flt)\n    sparse = bm25_index.search(query, top_k=50, filter=flt)\n    # each is a list of chunk ids, best first\n\n    scores = {}\n    for results in (dense, sparse):\n        for rank, cid in enumerate(results, start=1):\n            scores[cid] = scores.get(cid, 0) + 1 / (60 + rank)\n    shortlist = sorted(scores, key=scores.get, reverse=True)[:50]\n\n    pairs = [(query, chunks[cid].text) for cid in shortlist]\n    rr = reranker.predict(pairs)\n    ranked = sorted(zip(shortlist, rr), key=lambda t: -t[1])\n    return [cid for cid, s in ranked[:k] if s > 0.2]'
            })
          ];
        }
      }
    ],

    summary: [
      '<b>Dense search</b> understands meaning but blurs exact tokens; <b>BM25</b> nails exact words but misses synonyms. Their failures are mirror images.',
      'BM25 scores a chunk by its matching words, weighted by <b>IDF</b> (rare words count more), with saturation for repeats and a penalty for long chunks.',
      '<b>Hybrid search</b> runs both and merges with <b>Reciprocal Rank Fusion</b>: Σ 1/(60 + rank). It uses ranks, so the incompatible score scales never matter.',
      'A <b>cross-encoder</b> reads question and chunk together and is far more accurate, but cannot be precomputed — so it <b>re-ranks</b> a shortlist of ~50, not the whole index.',
      '<b>Query rewriting</b> fixes the input: condense follow-ups into standalone queries, try several phrasings (multi-query), or search with a hypothetical answer (HyDE).',
      '<b>Metadata filters</b> remove relevant-but-wrong chunks (stale, out of scope, not permitted). Apply them <b>inside</b> the search (pre-filter) so you still get k results.'
    ],

    quiz: [
      {
        q: 'A user searches for <code>error E-4012</code>. The right chunk contains that exact code but dense search ranks it 9th. Which upgrade helps most directly?',
        options: ['A bigger embedding model', 'Hybrid search: BM25 will strongly match the rare token "e-4012"', 'HyDE', 'Post-filtering'],
        answer: 1,
        why: 'Exact, rare tokens are the classic dense-retrieval blind spot. BM25 gives a rare token a high IDF, so the one chunk containing it scores highly, and RRF brings it into the fused list.'
      },
      {
        q: 'Why does RRF use <code>1/(60 + rank)</code> instead of adding the cosine score and the BM25 score?',
        options: ['Because ranks are faster to compute', 'Because cosine and BM25 are on unrelated scales, so a raw sum lets BM25 dominate', 'Because BM25 scores can be negative', 'Because the vector database does not return scores'],
        answer: 1,
        why: 'Cosine sits in a narrow band below 1 while BM25 is unbounded. In the toy example BM25 ranged 0–3.37, swamping cosine differences of a few tenths. Ranks put both lists on the same footing.'
      },
      {
        q: 'Why is a cross-encoder used only to re-rank a shortlist, rather than to search the whole index?',
        options: ['It is less accurate than a bi-encoder', 'It cannot handle long chunks', 'Its score depends on the question, so it needs one full model pass per chunk per query — nothing can be precomputed', 'It only works with BM25 results'],
        answer: 2,
        why: 'A bi-encoder stores chunk vectors once and only encodes the question at query time. A cross-encoder must read each (question, chunk) pair together, so a million chunks would mean a million forward passes per question.'
      },
      {
        q: 'In HyDE, the LLM\'s hypothetical answer said "15 days" but the handbook says 20. What happens?',
        options: ['The user is told 15 days', 'Nothing bad: the fake answer is only used as a search vector; the final answer comes from the retrieved real chunk', 'Retrieval fails because the numbers do not match', 'The vector database rejects the query'],
        answer: 1,
        why: 'The hypothetical document is a search probe. It is embedded, used to find real chunks, and thrown away. What matters is that it is shaped like an answer, which brings it closer to answer-like chunks.'
      },
      {
        q: 'You ask for top-3 and then, in your own code, drop chunks the user may not read. Sometimes you get zero chunks back. Why?',
        options: ['The embedding model is broken', 'This is post-filtering: all three top hits were disallowed, and nothing refills the list', 'k is too large', 'RRF removed them'],
        answer: 1,
        why: 'Filtering after the search can only remove results. Pre-filtering — passing the filter to the vector database so it searches only allowed chunks — always returns k results when k allowed chunks exist.'
      }
    ]
  });
})();
