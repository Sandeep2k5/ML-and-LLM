/* 03-rag / 07 — Evaluating RAG
   A five-question evaluation set, retrieval metrics (hit/recall@k, precision@k, MRR)
   computed from real ranked lists, answer metrics (faithfulness, answer relevance,
   context precision/recall, correctness), LLM-as-judge with agreement and kappa,
   and the evaluation loop. Retrieval numbers are computed below from the rankings. */

(function () {
  'use strict';

  /* ================= the evaluation set ================= */
  var NAME = { vac: 'vacation', sick: 'sick leave', hol: 'holidays', rem: 'remote', lap: 'laptop', exp: 'expenses' };
  var EVAL = [
    { id: 'q1', q: 'How many vacation days do new employees get?', short: 'q1 vacation', gold: 'vac', ref: '20 days per year, accrued monthly.' },
    { id: 'q2', q: 'How many sick days do I get?', short: 'q2 sick days', gold: 'sick', ref: '10 days of paid sick leave per year.' },
    { id: 'q3', q: 'How many public holidays are there?', short: 'q3 holidays', gold: 'hol', ref: '11 public holidays each year.' },
    { id: 'q4', q: 'When do new employees get their laptop?', short: 'q4 laptop', gold: 'lap', ref: 'On their first day.' },
    { id: 'q5', q: 'Do I need a receipt for a $60 dinner?', short: 'q5 $60 receipt', gold: 'exp', ref: 'Yes: expenses over $50 need a receipt and manager approval.' }
  ];
  /* top-5 lists returned by the plain dense retriever from lesson 3.5 */
  var RUN = {
    dense: [
      ['vac', 'sick', 'hol', 'rem', 'lap'],
      ['vac', 'sick', 'hol', 'rem', 'exp'],
      ['hol', 'vac', 'sick', 'rem', 'exp'],
      ['vac', 'sick', 'rem', 'lap', 'hol'],
      ['rem', 'sick', 'vac', 'hol', 'lap']
    ],
    hybrid: [
      ['vac', 'sick', 'lap', 'rem', 'hol'],
      ['sick', 'vac', 'hol', 'rem', 'exp'],
      ['hol', 'vac', 'sick', 'rem', 'exp'],
      ['vac', 'lap', 'sick', 'rem', 'hol'],
      ['rem', 'sick', 'exp', 'vac', 'lap']
    ],
    rerank: [
      ['vac', 'sick', 'hol', 'lap', 'rem'],
      ['sick', 'vac', 'hol', 'rem', 'exp'],
      ['hol', 'vac', 'sick', 'rem', 'exp'],
      ['lap', 'vac', 'sick', 'rem', 'hol'],
      ['rem', 'exp', 'sick', 'vac', 'lap']
    ]
  };
  var CONFIGS = ['dense', 'hybrid', 'rerank'];
  var CNAME = { dense: 'dense', hybrid: 'hybrid (BM25 + dense)', rerank: 'hybrid + re-rank' };

  function rankOfGold(cfg, i) { var r = RUN[cfg][i].indexOf(EVAL[i].gold); return r < 0 ? null : r + 1; }
  function hitAt(cfg, i, k) { var r = rankOfGold(cfg, i); return r != null && r <= k ? 1 : 0; }
  function mean(a) { return a.reduce(function (s, v) { return s + v; }, 0) / a.length; }
  function recallAt(cfg, k) { return mean(EVAL.map(function (_, i) { return hitAt(cfg, i, k); })); }
  function precisionAt(cfg, k) { return mean(EVAL.map(function (_, i) { return hitAt(cfg, i, k) / k; })); }
  function rr(cfg, i) { var r = rankOfGold(cfg, i); return r == null ? 0 : 1 / r; }
  function mrr(cfg) { return mean(EVAL.map(function (_, i) { return rr(cfg, i); })); }
  var DR = EVAL.map(function (_, i) { return rankOfGold('dense', i); });   // 1 2 1 4 null

  /* ================= answer-level example (q1) ================= */
  var CONTEXT = ['vac', 'sick', 'hol'];                        // top-3 chunks put in the prompt
  var CHUNK_TEXT = {
    vac: 'New employees receive 20 days of paid vacation per year, accrued monthly.',
    sick: 'Employees get 10 days of paid sick leave per year.',
    hol: 'The office closes on 11 public holidays each year.'
  };
  var ANSWER = 'New employees get 20 days of paid vacation per year, accrued monthly. Unused days roll over to the next year.';
  var CLAIMS = [
    { t: 'New employees get 20 vacation days per year.', ok: true, src: 'vac' },
    { t: 'Vacation is accrued monthly.', ok: true, src: 'vac' },
    { t: 'Unused days roll over to the next year.', ok: false, src: null }
  ];
  var FAITH = CLAIMS.filter(function (c) { return c.ok; }).length / CLAIMS.length;
  /* answer relevance: questions an LLM generates back from the answer, cosine to the real question (toy model outputs) */
  var BACKQ = [
    { t: 'How many vacation days do new employees get?', s: 0.97 },
    { t: 'How is vacation time accrued?', s: 0.88 },
    { t: 'Do unused vacation days roll over?', s: 0.71 }
  ];
  var ANS_REL = mean(BACKQ.map(function (b) { return b.s; }));
  /* context precision (rank-aware): average of precision@i over the ranks i that hold a useful chunk */
  var USEFUL = CONTEXT.map(function (id) { return id === 'vac' ? 1 : 0; });
  function ctxPrecision(useful) {
    var hits = 0, sum = 0;
    useful.forEach(function (u, i) { if (u) { hits++; sum += hits / (i + 1); } });
    return hits ? sum / hits : 0;
  }
  var CTX_P = ctxPrecision(USEFUL);
  var CTX_P_BAD = ctxPrecision([0, 0, 1]);
  /* context recall: fraction of the reference answer's claims that the context supports */
  var REF_CLAIMS = [{ t: '20 days per year', ok: true }, { t: 'accrued monthly', ok: true }];
  var CTX_R = REF_CLAIMS.filter(function (c) { return c.ok; }).length / REF_CLAIMS.length;
  /* correctness: claim overlap with the reference */
  var TP = 2, FP = 1, FN = 0;
  var C_P = TP / (TP + FP), C_R = TP / (TP + FN), C_F1 = 2 * C_P * C_R / (C_P + C_R);

  /* ================= judge vs humans (20 labelled answers) ================= */
  var CM = [[9, 1], [1, 9]];                                   // rows: human faithful / not; cols: judge faithful / not
  var CM_N = CM[0][0] + CM[0][1] + CM[1][0] + CM[1][1];
  var AGREE = (CM[0][0] + CM[1][1]) / CM_N;
  var PH = (CM[0][0] + CM[0][1]) / CM_N, PJ = (CM[0][0] + CM[1][0]) / CM_N;
  var PE = PH * PJ + (1 - PH) * (1 - PJ);
  var KAPPA = (AGREE - PE) / (1 - PE);

  /* ================= scoreboard (faithfulness and latency are toy measurements) ================= */
  var FAITH_BY = { dense: 0.80, hybrid: 0.87, rerank: 0.93 };
  var LAT_BY = { dense: 120, hybrid: 160, rerank: 290 };

  function f2(v) { return v.toFixed(2); }
  function f3(v) { return v.toFixed(3); }
  function pct(v) { return Math.round(v * 100) + '%'; }

  /* ================= drawing helpers ================= */
  function title(t, tone) {
    return LV.S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w) {
    return LV.S.text({ key: 'n', x: 500, y: y || 500, anchor: 'top', w: w || 780, cls: 'wrap center neutraltext', size: 14, text: t });
  }
  /* the 5 × 5 grid of retrieved chunks, gold cells highlighted */
  var GRID = { key: 'grid', x: 220, y: 110, cell: 104, cellH: 40, gap: 5, tone: 'teal', cellSize: 13,
    rowLabels: EVAL.map(function (e) { return e.short; }), colLabels: ['rank 1', 'rank 2', 'rank 3', 'rank 4', 'rank 5'] };
  function grid(cfg, opts) {
    opts = opts || {};
    var s = {}, k;
    for (k in GRID) s[k] = GRID[k];
    if (opts.x != null) s.x = opts.x;
    s.data = RUN[cfg].map(function (row) { return row.map(function (id) { return NAME[id]; }); });
    var gold = [];
    EVAL.forEach(function (e, i) { var r = rankOfGold(cfg, i); if (r && (!opts.k || r <= opts.k)) gold.push([i, r - 1]); });
    var hl = [];
    if (opts.k) { var cols = []; for (var c = 0; c < opts.k; c++) cols.push(c); hl.push({ cols: cols, tone: 'orange' }); }
    if (opts.rows) hl.push({ rows: opts.rows, tone: 'orange' });
    hl.push({ cells: gold, tone: 'green' });
    s.hl = hl;
    if (opts.focus) s.focus = true;
    s.showShape = '5 questions × top 5';
    return LV.S.matrix(s);
  }
  function gridGeom() { var s = {}, k; for (k in GRID) s[k] = GRID[k]; s.data = RUN.dense.map(function (r) { return r.map(function (id) { return NAME[id]; }); }); return LV.S.matrixGeom(s); }

  LV.create({
    glossary: {
      'evaluation set': 'A fixed list of test questions, each with the chunk(s) that should be retrieved and a reference answer. You run every version of your system on it and compare scores.',
      'gold chunk': 'The chunk a human marked as the one that actually contains the answer to a test question.',
      'reference answer': 'A correct answer to a test question, written or checked by a human, used to judge the system\'s answer.',
      'hit@k': '1 if at least one gold chunk is in the top k results, otherwise 0. Averaged over questions it is called hit rate.',
      'recall@k': 'Of all the gold chunks for a question, the fraction that appear in the top k. With one gold chunk per question it equals hit@k.',
      'precision@k': 'Of the k chunks returned, the fraction that are gold. Falls as k grows, because you add more chunks than there are right answers.',
      'MRR': 'Mean Reciprocal Rank: for each question take 1 / (rank of the first gold chunk), or 0 if it is missing, then average. Rewards putting the right chunk near the top.',
      'faithfulness': 'The fraction of claims in the answer that are supported by the retrieved context. Low faithfulness = hallucination, even if the claim happens to be true.',
      'claim': 'One atomic, checkable statement extracted from an answer, e.g. "vacation is accrued monthly".',
      'answer relevance': 'How directly the answer addresses the question that was asked, regardless of whether it is true.',
      'context precision': 'Of the chunks put in the prompt, how many were actually useful — weighted so useful chunks near the top count most.',
      'context recall': 'The fraction of the reference answer\'s claims that can be found in the retrieved chunks. Measures whether retrieval brought everything needed.',
      'LLM-as-judge': 'Using an LLM with a grading prompt to score answers (faithful? relevant? correct?) instead of a human, so evaluation can run on every change.',
      'Cohen\'s kappa': 'Agreement between two raters corrected for the agreement they would reach by chance. 0 = chance level, 1 = perfect.',
      'regression': 'A change that makes a metric worse than it was before. Evaluation in CI exists to catch these before users do.',
      'abstention': 'The system correctly saying it does not know, when the documents do not contain the answer.'
    },

    steps: [
      /* ================= 1. why measure ================= */
      {
        chapter: 'Why measure',
        title: '"It seems to work" is not a measurement',
        text: '<p>You built the pipeline, asked it <i>"How many vacation days do new employees get?"</i>, and it said 20. Ship it?</p>' +
          '<p>One good answer tells you almost nothing. Last lesson offered six upgrades — BM25, RRF, re-rankers, rewriting, HyDE, filters — and every one costs latency and money. Without numbers you cannot tell which ones help <i>your</i> documents, or whether yesterday\'s prompt tweak broke something.</p>' +
          '<p>This lesson builds those numbers, from a tiny test set you can check by hand.</p>' +
          '<div class="note analogy">Trying a few questions by hand is like tasting one spoon of soup. An evaluation set is the recipe test kitchen: the same dishes, cooked the same way, scored every time you change an ingredient.</div>',
        scene: function (S) {
          return [
            title('One question, one good answer… now what?'),
            S.token({ key: 'q', x: 500, y: 110, anchor: 'top', text: EVAL[0].q, tone: 'accent', size: 15 }),
            S.box({ key: 'sys', x: 500, y: 180, anchor: 'top', w: 260, h: 60, tone: 'purple', bold: true, size: 15, text: 'RAG pipeline' }),
            S.box({ key: 'ans', x: 500, y: 290, anchor: 'top', w: 420, h: 50, tone: 'green', size: 15, text: '"New employees get 20 days per year."' }),
            S.arrow({ key: 'a1', from: 'q', to: 'sys', tone: 'accent' }),
            S.arrow({ key: 'a2', from: 'sys', to: 'ans', tone: 'green' }),
            S.box({ key: 'u1', x: 90, y: 400, w: 250, h: 70, tone: 'orange', size: 14, text: 'Does it work on the\nother 500 questions?' }),
            S.box({ key: 'u2', x: 375, y: 400, w: 250, h: 70, tone: 'orange', size: 14, text: 'Is hybrid search\nworth +40 ms?' }),
            S.box({ key: 'u3', x: 660, y: 400, w: 250, h: 70, tone: 'orange', size: 14, text: 'Did today\'s prompt\nchange break anything?' })
          ];
        }
      },
      {
        chapter: 'Why measure',
        title: 'Two halves, two kinds of failure',
        text: '<p>A RAG system can go wrong in two separate places, and they need separate measurements:</p>' +
          '<ul><li><span class="c-teal">Retrieval</span>: did the right chunk make it into the prompt? If not, the LLM never had a chance.</li>' +
          '<li><span class="c-green">Generation</span>: given the chunks, did the LLM answer correctly, using only what they say?</li></ul>' +
          '<p>Measuring only the final answer hides <i>where</i> the fault is. A wrong answer caused by a missing chunk needs a retrieval fix; one caused by the model ignoring a perfectly good chunk needs a prompt or model fix.</p>',
        scene: function (S) {
          return [
            title('Measure each half on its own'),
            S.token({ key: 'q', x: 90, y: 200, text: 'question', tone: 'accent', size: 15 }),
            S.region({ key: 'rr', x: 230, y: 130, w: 300, h: 200, title: 'retrieval', tone: 'teal' }),
            S.region({ key: 'rg', x: 600, y: 130, w: 300, h: 200, title: 'generation', tone: 'green' }),
            S.box({ key: 'sys', x: 280, y: 180, w: 200, h: 60, tone: 'teal', bold: true, size: 15, text: 'retriever' }),
            S.box({ key: 'llm', x: 650, y: 180, w: 200, h: 60, tone: 'purple', bold: true, size: 15, text: 'LLM' }),
            S.arrow({ key: 'a0', from: 'q', to: 'sys', tone: 'accent' }),
            S.arrow({ key: 'a1', from: 'sys', to: 'llm', tone: 'teal', flow: true, label: 'top-k chunks' }),
            S.text({ key: 'm1', x: 380, y: 270, anchor: 'top', text: 'right chunk found?\nranked high?', size: 13.5, tone: 'teal', cls: 'center' }),
            S.text({ key: 'm2', x: 750, y: 270, anchor: 'top', text: 'answer supported?\nanswer on topic? correct?', size: 13.5, tone: 'green', cls: 'center' }),
            note('Chapter 2 measures the left box. Chapter 3 measures the right box.', 400)
          ];
        }
      },
      {
        chapter: 'Why measure',
        title: 'The evaluation set',
        text: '<p>Everything starts with an <span class="term">evaluation set</span>: a fixed list of test questions. For each one a human records two things:</p>' +
          '<ul><li>the <span class="term">gold chunk</span> — the chunk that actually contains the answer (green);</li>' +
          '<li>a <span class="term">reference answer</span> — what a correct reply says.</li></ul>' +
          '<p>Ours has 5 questions over the Acme handbook. q1 is our running question; q5 includes a dollar amount, which you may remember is a blind spot for pure dense search.</p>' +
          '<div class="note scale">Real evaluation sets start at 50–100 questions and grow to a few thousand. Five is enough to compute every metric by hand; it is far too few to trust a 2% difference.</div>',
        scene: function (S) {
          var out = [title('5 questions · gold chunk · reference answer')];
          EVAL.forEach(function (e, i) {
            var y = 100 + i * 86;
            out.push(S.box({ key: 'eq' + i, x: 50, y: y, w: 400, h: 58, tone: 'accent', size: 13.5, text: e.id + '  ' + e.q }));
            out.push(S.box({ key: 'eg' + i, x: 480, y: y, w: 130, h: 58, tone: 'green', size: 14, bold: true, mono: true, text: NAME[e.gold] }));
            out.push(S.box({ key: 'er' + i, x: 640, y: y, w: 310, h: 58, tone: 'neutral', size: 13, text: e.ref }));
          });
          out.push(S.text({ key: 'h1', x: 250, y: 92, anchor: 'bottom', text: 'question', size: 13, bold: true, tone: 'accent' }));
          out.push(S.text({ key: 'h2', x: 545, y: 92, anchor: 'bottom', text: 'gold chunk', size: 13, bold: true, tone: 'green' }));
          out.push(S.text({ key: 'h3', x: 795, y: 92, anchor: 'bottom', text: 'reference answer', size: 13, bold: true, tone: 'muted' }));
          return out;
        }
      },

      /* ================= 2. retrieval metrics ================= */
      {
        chapter: 'Retrieval metrics',
        title: 'Run the retriever on every question',
        text: '<p>Run the plain dense retriever on all 5 questions and record its top 5 for each. Each row is one question; each column is a rank. <span class="c-green">Green</span> marks where the gold chunk landed.</p>' +
          '<p>Reading the gold positions: q1 rank ' + DR[0] + ', q2 rank ' + DR[1] + ', q3 rank ' + DR[2] + ', q4 rank ' + DR[3] + ', and q5 — <span class="c-red">nowhere</span>. The expenses chunk is not in q5\'s top 5 at all: "$60" is the exact-token blind spot from the last lesson.</p>' +
          '<p>Every retrieval metric in this chapter is computed from nothing but this grid.</p>',
        scene: function (S) {
          var g = gridGeom();
          return [
            title('Dense retriever, top 5 per question'),
            grid('dense'),
            S.text({ key: 'miss', x: g.x + g.w + 14, y: g.rowY(4), anchor: 'left', text: '✗ gold missing', size: 13, bold: true, tone: 'red' }),
            note('Shape: 5 questions × 5 ranks. Green = the gold chunk for that row.', 420)
          ];
        }
      },
      {
        chapter: 'Retrieval metrics',
        title: 'Hit@1: was the top result right?',
        text: '<p>The simplest metric: look only at <b>rank 1</b>. If it is the gold chunk, score 1, else 0. Average over the questions.</p>' +
          '<p>Rank 1 is gold for q1 and q3. So <span class="term">hit@k</span> with k = 1 is 2 / 5 = <b>' + f2(recallAt('dense', 1)) + '</b>.</p>' +
          '<p>That looks terrible — but it ignores that q2 and q4 had the right chunk in the prompt anyway, just not first. For RAG, where the LLM reads several chunks, rank 1 is too strict.</p>',
        scene: function (S) {
          var g = gridGeom();
          var out = [title('k = 1: only the first column counts'), grid('dense', { k: 1, focus: true })];
          EVAL.forEach(function (e, i) {
            var h = hitAt('dense', i, 1);
            out.push(S.token({ key: 'hit' + i, x: g.x + g.w + 26, y: g.rowY(i), anchor: 'left', text: h ? '1' : '0', tone: h ? 'green' : 'red', size: 14, bold: true }));
          });
          out.push(S.box({ key: 'score', x: 500, y: 430, anchor: 'top', w: 300, h: 50, tone: 'orange', bold: true, mono: true, size: 16, text: 'hit@1 = 2 / 5 = ' + f2(recallAt('dense', 1)) }));
          return out;
        }
      },
      {
        chapter: 'Retrieval metrics',
        title: 'Recall@3: did it make the prompt?',
        text: '<p>If the prompt gets the top 3 chunks, what matters is whether the gold chunk is <i>anywhere</i> in the first 3 columns. That is <span class="term">recall@k</span> with k = 3.</p>' +
          '<p>q1 ✓ (rank 1), q2 ✓ (rank 2), q3 ✓ (rank 1), q4 ✗ (rank 4 — just missed), q5 ✗. So recall@3 = 3 / 5 = <b>' + f2(recallAt('dense', 3)) + '</b>.</p>' +
          '<div class="note">With one gold chunk per question, recall@k and hit@k are the same number. If a question needs two chunks (say, vacation <i>and</i> holidays for "how much time off in total?") and only one is in the top k, hit@k = 1 but recall@k = 0.5.</div>' +
          '<div class="note key">Set k in the metric to the k you actually put in the prompt. Recall@3 is the ceiling on answer quality: if the chunk is not in the prompt, no LLM can use it.</div>',
        scene: function (S) {
          var g = gridGeom();
          var out = [title('k = 3: the first three columns count'), grid('dense', { k: 3, focus: true })];
          EVAL.forEach(function (e, i) {
            var h = hitAt('dense', i, 3);
            out.push(S.token({ key: 'hit' + i, x: g.x + g.w + 26, y: g.rowY(i), anchor: 'left', text: h ? '1' : '0', tone: h ? 'green' : 'red', size: 14, bold: true }));
          });
          out.push(S.box({ key: 'score', x: 500, y: 430, anchor: 'top', w: 300, h: 50, tone: 'orange', bold: true, mono: true, size: 16, text: 'recall@3 = 3 / 5 = ' + f2(recallAt('dense', 3)) }));
          return out;
        }
      },
      {
        chapter: 'Retrieval metrics',
        title: 'Precision@3: how much of the prompt is noise?',
        text: '<p><span class="term">precision@k</span> asks the opposite question: of the k chunks returned, what fraction were gold?</p>' +
          '<p>For q1: 1 gold out of 3 = 0.33. For q4 and q5: 0 out of 3. Averaged: (1 + 1 + 1 + 0 + 0) / 3 / 5 = <b>' + f2(precisionAt('dense', 3)) + '</b>.</p>' +
          '<p>Why care? Every non-gold chunk is noise the LLM has to read past — it costs tokens, and an irrelevant-but-plausible chunk (sick leave, for a vacation question) can mislead the answer.</p>' +
          '<div class="note warn">With one gold chunk per question, precision@3 can never exceed 1/3. A low precision is not automatically bad; compare it across configurations, not against 1.0.</div>',
        scene: function (S) {
          var g = gridGeom();
          var out = [title('Precision@3 = gold found / 3'), grid('dense', { k: 3, focus: true })];
          EVAL.forEach(function (e, i) {
            var h = hitAt('dense', i, 3);
            out.push(S.token({ key: 'hit' + i, x: g.x + g.w + 26, y: g.rowY(i), anchor: 'left', text: h + '/3', tone: h ? 'green' : 'red', size: 14, bold: true }));
          });
          out.push(S.box({ key: 'score', x: 500, y: 430, anchor: 'top', w: 300, h: 50, tone: 'orange', bold: true, mono: true, size: 16, text: 'precision@3 = ' + f2(precisionAt('dense', 3)) }));
          return out;
        }
      },
      {
        chapter: 'Retrieval metrics',
        title: 'Try it: the k trade-off',
        text: '<p>Drag k from 1 to 5. Watch the two numbers pull in opposite directions:</p>' +
          '<ul><li><b>recall@k</b> rises: a bigger net catches more gold chunks (q4 gets in at k = 4).</li>' +
          '<li><b>precision@k</b> falls: every extra slot is mostly noise.</li></ul>' +
          '<p>q5 never gets in, at any k up to 5. No amount of widening fixes a chunk the retriever does not rank at all — that needs a better retriever (hybrid search) rather than a bigger k.</p>' +
          '<p>This is exactly why the last lesson retrieved wide (top 50) and then re-ranked down to a short prompt: high recall from the first stage, high precision from the second.</p>',
        scene: function (S, ctx) {
          var k = ctx.state.k || 3;
          var g = gridGeom();
          var out = [title('recall@k vs precision@k'), grid('dense', { k: k, focus: true })];
          EVAL.forEach(function (e, i) {
            var h = hitAt('dense', i, k);
            out.push(S.token({ key: 'hit' + i, x: g.x + g.w + 26, y: g.rowY(i), anchor: 'left', text: h ? '1' : '0', tone: h ? 'green' : 'red', size: 14, bold: true }));
          });
          out.push(S.html({
            key: 'ui', x: 60, y: 420, w: 280, h: 74,
            html: '<div style="font-size:14px;font-weight:600;margin-bottom:6px">k = <span id="kv">3</span></div>' +
              '<input id="ks" type="range" min="1" max="5" step="1" value="3" style="width:100%">' +
              '<div style="font-size:12px;color:var(--muted);margin-top:3px">chunks put in the prompt</div>'
          }));
          out.push(S.box({ key: 'score', x: 390, y: 425, w: 260, h: 56, tone: 'green', bold: true, mono: true, size: 16, text: 'recall@' + k + ' = ' + f2(recallAt('dense', k)) }));
          out.push(S.box({ key: 'score2', x: 680, y: 425, w: 260, h: 56, tone: 'orange', bold: true, mono: true, size: 16, text: 'precision@' + k + ' = ' + f2(precisionAt('dense', k)) }));
          return out;
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var s = el.querySelector('#ks'), out = el.querySelector('#kv');
          if (!s) return;
          var k = ctx.state.k || 3;
          s.value = String(k); out.textContent = String(k);
          function on() { ctx.state.k = parseInt(s.value, 10); out.textContent = String(ctx.state.k); ctx.refresh(); }
          s.addEventListener('input', on);
          return function () { s.removeEventListener('input', on); };
        }
      },
      {
        chapter: 'Retrieval metrics',
        title: 'Reciprocal rank: position matters',
        text: '<p>Recall@3 treats "rank 1" and "rank 3" the same. But LLMs pay most attention to what comes first, and you might later shrink k. So we also want a metric that rewards ranking the gold chunk <b>high</b>.</p>' +
          '<p>The <b>reciprocal rank</b> of a question is <code>1 / rank</code> of its gold chunk: rank 1 → 1, rank 2 → 0.5, rank 4 → 0.25, missing → 0.</p>' +
          '<p>Each question\'s value is written beside its row.</p>',
        scene: function (S) {
          var g = gridGeom();
          var out = [title('Reciprocal rank = 1 / position of the gold chunk'), grid('dense')];
          EVAL.forEach(function (e, i) {
            var r = rankOfGold('dense', i);
            out.push(S.token({ key: 'hit' + i, x: g.x + g.w + 26, y: g.rowY(i), anchor: 'left', text: r ? '1/' + r + ' = ' + f2(1 / r) : 'missing = 0', tone: r ? (r === 1 ? 'green' : 'orange') : 'red', size: 14, bold: true }));
          });
          return out;
        }
      },
      {
        chapter: 'Retrieval metrics',
        title: 'MRR: the average reciprocal rank',
        text: '<p>Average the five reciprocal ranks and you have <span class="term">MRR</span>, Mean Reciprocal Rank:</p>' +
          '<div class="formula">MRR = (1 + 0.5 + 1 + 0.25 + 0) / 5 = ' + f3(mrr('dense')) + '</div>' +
          '<p>Read it as: "on average, the first right chunk shows up around position 1 / ' + f3(mrr('dense')) + ' ≈ ' + (1 / mrr('dense')).toFixed(1) + '" — though the missing q5 drags that down hard. One question with the gold chunk missing costs as much as two questions at rank 2.</p>' +
          '<div class="note warn">A high MRR does not mean the LLM had everything it needed. MRR looks only at the <i>first</i> gold chunk. For multi-chunk questions, report recall@k beside it — the pair answers "is it in the prompt?" and "how high?".</div>',
        deeper: '<p><b>nDCG@k</b> (normalised discounted cumulative gain) generalises this: every relevant chunk, not just the first, earns credit that shrinks with position (1 / log₂(rank + 1)), and graded relevance (very / somewhat relevant) is allowed. It is the standard in search-engine benchmarks such as BEIR and MTEB.</p>',
        scene: function (S) {
          var vals = EVAL.map(function (_, i) { return rr('dense', i); });
          return [
            title('MRR = mean of the reciprocal ranks'),
            S.bars({ key: 'rrb', x: 150, y: 110, w: 560, h: 260, values: vals, labels: EVAL.map(function (e) { return e.short; }), max: 1, tone: 'teal', hl: 4, hlTone: 'red', digits: 2, label: 'reciprocal rank per question', labelSize: 11.5 }),
            S.box({ key: 'score', x: 760, y: 200, w: 200, h: 70, tone: 'orange', bold: true, mono: true, size: 17, text: 'MRR\n= ' + f3(mrr('dense')) }),
            note('q5 contributes 0 — the bar you cannot see. Fixing that one question would raise MRR by 0.2 on its own.', 450)
          ];
        }
      },
      {
        chapter: 'Retrieval metrics',
        title: 'Compare retrievers on the same set',
        text: '<p>Now the payoff. Run the same 5 questions through the three retrievers from last lesson and compute the same metrics:</p>' +
          '<ul><li><b>dense</b>: recall@3 ' + f2(recallAt('dense', 3)) + ', MRR ' + f3(mrr('dense')) + '</li>' +
          '<li><b>hybrid</b>: recall@3 ' + f2(recallAt('hybrid', 3)) + ', MRR ' + f3(mrr('hybrid')) + ' — BM25 matched "$" amounts and brought expenses into q5\'s top 3</li>' +
          '<li><b>hybrid + re-rank</b>: recall@3 ' + f2(recallAt('rerank', 3)) + ', MRR ' + f3(mrr('rerank')) + ' — the re-ranker pulled the laptop chunk to rank 1 for q4</li></ul>' +
          '<p>Now "is hybrid search worth it?" has an answer you can defend — on <i>your</i> documents, not a blog post\'s.</p>',
        scene: function (S) {
          return [
            title('Same questions, three retrievers'),
            S.bars({ key: 'cr', x: 90, y: 120, w: 380, h: 260, values: CONFIGS.map(function (c) { return recallAt(c, 3); }), labels: ['dense', 'hybrid', '+ re-rank'], max: 1, tone: 'teal', hl: 2, hlTone: 'green', digits: 2, label: 'recall@3' }),
            S.bars({ key: 'cm', x: 530, y: 120, w: 380, h: 260, values: CONFIGS.map(mrr), labels: ['dense', 'hybrid', '+ re-rank'], max: 1, tone: 'teal', hl: 2, hlTone: 'green', digits: 3, label: 'MRR' }),
            note('Each bar is computed from a 5 × 5 grid like the one you just read, one grid per retriever.', 460)
          ];
        }
      },

      /* ================= 3. answer metrics ================= */
      {
        chapter: 'Judging the answer',
        title: 'Perfect retrieval, flawed answer',
        text: '<p>Retrieval for q1 was perfect: the vacation chunk is at rank 1. Here are the three chunks that went into the prompt, and the answer the LLM wrote.</p>' +
          '<p>Read it carefully. The first sentence is right. The second — <span class="c-red">"Unused days roll over to the next year"</span> — appears in none of the chunks. The model filled a gap with something that sounds like a typical HR policy.</p>' +
          '<p>Retrieval metrics cannot see this. We need metrics on the answer itself.</p>',
        scene: function (S) {
          var out = [title('q1: the context and the answer')];
          CONTEXT.forEach(function (id, i) {
            out.push(S.box({ key: 'ctx' + i, x: 60, y: 110 + i * 70, w: 420, h: 54, tone: id === 'vac' ? 'green' : 'teal', size: 13, text: (i + 1) + '. ' + CHUNK_TEXT[id] }));
          });
          out.push(S.region({ key: 'cr', x: 45, y: 95, w: 450, h: 225, title: 'context (top 3)', tone: 'teal' }));
          out.push(S.box({ key: 'ans1', x: 560, y: 130, w: 380, h: 56, tone: 'green', size: 14, text: 'New employees get 20 days of paid\nvacation per year, accrued monthly.' }));
          out.push(S.box({ key: 'ans2', x: 560, y: 196, w: 380, h: 46, tone: 'red', size: 14, text: 'Unused days roll over to the next year.', pulse: true }));
          out.push(S.region({ key: 'ar', x: 545, y: 105, w: 410, h: 155, title: 'answer', tone: 'green' }));
          out.push(S.arrow({ key: 'ca', from: 'cr', to: 'ar', tone: 'muted', flow: true }));
          out.push(note('Fluent, confident, built on a real chunk — and partly invented. This is the failure users notice most.', 400));
          return out;
        }
      },
      {
        chapter: 'Judging the answer',
        title: 'Faithfulness, step 1: split into claims',
        text: '<p><span class="term">Faithfulness</span> asks: is every statement in the answer backed by the context?</p>' +
          '<p>To check that, first break the answer into atomic <span class="term">claim</span>s — single facts that are each either supported or not. An LLM does this split; the prompt is roughly "list every factual statement in this answer, one per line".</p>' +
          '<p>Our answer becomes <b>' + CLAIMS.length + ' claims</b>. The first sentence alone contained two (the number, and the accrual).</p>',
        scene: function (S) {
          var out = [title('One answer → ' + CLAIMS.length + ' atomic claims')];
          out.push(S.box({ key: 'ans1', x: 60, y: 130, w: 380, h: 56, tone: 'green', size: 14, text: 'New employees get 20 days of paid\nvacation per year, accrued monthly.' }));
          out.push(S.box({ key: 'ans2', x: 60, y: 196, w: 380, h: 46, tone: 'neutral', size: 14, text: 'Unused days roll over to the next year.' }));
          out.push(S.region({ key: 'ar', x: 45, y: 105, w: 410, h: 155, title: 'answer', tone: 'green' }));
          CLAIMS.forEach(function (c, i) {
            out.push(S.box({ key: 'cl' + i, x: 560, y: 110 + i * 74, w: 380, h: 54, tone: 'orange', size: 14, text: 'claim ' + (i + 1) + ': ' + c.t, from: i < 2 ? 'ans1' : 'ans2', delay: i * 150 }));
          });
          out.push(S.arrow({ key: 'sa', from: 'ar', to: 'cl1', tone: 'purple', label: 'LLM splits', labelDy: -12 }));
          return out;
        }
      },
      {
        chapter: 'Judging the answer',
        title: 'Faithfulness, step 2: check each claim',
        text: '<p>Now check each claim against the context: can it be inferred from the retrieved chunks?</p>' +
          '<ul><li>Claim 1 — 20 days: ✓ supported by chunk 1.</li><li>Claim 2 — accrued monthly: ✓ supported by chunk 1.</li><li>Claim 3 — rollover: <span class="c-red">✗ not in any chunk</span>.</li></ul>' +
          '<div class="formula">faithfulness = supported claims / all claims = 2 / 3 = ' + f2(FAITH) + '</div>' +
          '<div class="note warn">Faithfulness is <b>not</b> truth. If Acme really does let days roll over, claim 3 is true — and still unfaithful, because the model did not get it from the documents. In RAG, an answer you cannot trace to a source is a hallucination even when it is lucky.</div>',
        scene: function (S) {
          var out = [title('faithfulness = ' + CLAIMS.filter(function (c) { return c.ok; }).length + ' / ' + CLAIMS.length + ' = ' + f2(FAITH))];
          out.push(S.box({ key: 'ctx0', x: 60, y: 130, w: 380, h: 54, tone: 'green', size: 13, text: '1. ' + CHUNK_TEXT.vac }));
          out.push(S.box({ key: 'ctx1', x: 60, y: 200, w: 380, h: 54, tone: 'teal', size: 13, text: '2. ' + CHUNK_TEXT.sick, dim: true }));
          out.push(S.box({ key: 'ctx2', x: 60, y: 270, w: 380, h: 54, tone: 'teal', size: 13, text: '3. ' + CHUNK_TEXT.hol, dim: true }));
          out.push(S.region({ key: 'cr', x: 45, y: 105, w: 410, h: 235, title: 'context', tone: 'teal' }));
          CLAIMS.forEach(function (c, i) {
            out.push(S.box({ key: 'cl' + i, x: 560, y: 110 + i * 74, w: 380, h: 54, tone: c.ok ? 'green' : 'red', size: 14, text: (c.ok ? '✓ ' : '✗ ') + 'claim ' + (i + 1) + ': ' + c.t }));
            if (c.ok) out.push(S.arrow({ key: 'sp' + i, from: 'ctx0@right', to: 'cl' + i + '@left', tone: 'green', dashed: true }));
          });
          out.push(S.box({ key: 'score', x: 560, y: 360, w: 380, h: 50, tone: 'orange', bold: true, mono: true, size: 16, text: 'faithfulness = ' + f2(FAITH) }));
          return out;
        }
      },
      {
        chapter: 'Judging the answer',
        title: 'Answer relevance: did it answer the question?',
        text: '<p>An answer can be 100% faithful and still useless: "Employees get 10 days of sick leave" is perfectly supported by chunk 2, and has nothing to do with vacation.</p>' +
          '<p><span class="term">Answer relevance</span> measures whether the answer addresses the question. A neat trick for computing it (used by RAGAS): ask an LLM to <b>guess which questions this answer is answering</b>, embed those guesses, and take their cosine with the real question.</p>' +
          '<p>Here the three guesses score ' + BACKQ.map(function (b) { return f2(b.s); }).join(', ') + ' → mean <b>' + f2(ANS_REL) + '</b>. The rollover tangent produced a question nobody asked, which pulls the score down.</p>' +
          '<div class="note">The cosine values are illustrative embedding-model outputs; the mean is computed from them.</div>',
        scene: function (S) {
          var out = [title('Reverse-generate questions, compare to the real one')];
          out.push(S.token({ key: 'q', x: 500, y: 76, anchor: 'top', text: EVAL[0].q, tone: 'accent', size: 15 }));
          out.push(S.box({ key: 'ans1', x: 60, y: 160, w: 380, h: 80, tone: 'green', size: 14, text: 'answer:\nNew employees get 20 days … accrued\nmonthly. Unused days roll over …' }));
          BACKQ.forEach(function (b, i) {
            out.push(S.box({ key: 'bq' + i, x: 540, y: 140 + i * 66, w: 300, h: 48, tone: i === 2 ? 'orange' : 'accent', size: 13.5, text: b.t }));
            out.push(S.token({ key: 'bs' + i, x: 870, y: 164 + i * 66, anchor: 'left', text: f2(b.s), tone: i === 2 ? 'orange' : 'green', size: 14, bold: true }));
          });
          out.push(S.arrow({ key: 'ra', from: 'ans1', to: 'bq1', tone: 'purple', label: 'LLM guesses', labelDy: -12 }));
          out.push(S.box({ key: 'score', x: 540, y: 360, w: 360, h: 50, tone: 'orange', bold: true, mono: true, size: 16, text: 'answer relevance = ' + f2(ANS_REL) }));
          out.push(S.text({ key: 'cl', x: 870, y: 120, anchor: 'bottom', text: 'cos to q', size: 12, tone: 'muted' }));
          return out;
        }
      },
      {
        chapter: 'Judging the answer',
        title: 'Context precision and context recall',
        text: '<p>Two more metrics judge the <i>retrieved context</i> using the reference answer — they work even when you never labelled gold chunks:</p>' +
          '<ul><li><span class="term">context precision</span>: was each chunk in the prompt actually useful, and were the useful ones on top? Only chunk 1 was useful, and it was at rank 1, so the score is <b>' + f2(CTX_P) + '</b>. Had it been at rank 3, it would be 1/3 = <b>' + f2(CTX_P_BAD) + '</b>.</li>' +
          '<li><span class="term">context recall</span>: can every claim in the <b>reference</b> answer be found in the context? "20 days" ✓, "accrued monthly" ✓ → <b>' + f2(CTX_R) + '</b>.</li></ul>' +
          '<p>Context recall is the answer-side cousin of recall@k: it tells you whether the LLM <i>could</i> have answered fully.</p>',
        deeper: '<p>Context precision is computed like average precision: for each rank i holding a useful chunk, take precision@i (useful so far / i), then average those. With useful flags [1, 0, 0] that is (1/1) / 1 = 1. With [0, 0, 1] it is (1/3) / 1 = 0.33.</p>',
        scene: function (S) {
          var out = [title('Judging the retrieved chunks')];
          CONTEXT.forEach(function (id, i) {
            out.push(S.box({ key: 'ctx' + i, x: 60, y: 120 + i * 70, w: 380, h: 54, tone: id === 'vac' ? 'green' : 'teal', size: 13, text: (i + 1) + '. ' + CHUNK_TEXT[id], dim: id !== 'vac' }));
            out.push(S.token({ key: 'uf' + i, x: 460, y: 147 + i * 70, anchor: 'left', text: USEFUL[i] ? 'useful' : 'not used', tone: USEFUL[i] ? 'green' : 'muted', size: 13 }));
          });
          out.push(S.box({ key: 'score', x: 60, y: 360, w: 380, h: 50, tone: 'orange', bold: true, mono: true, size: 16, text: 'context precision = ' + f2(CTX_P) }));
          out.push(S.box({ key: 'ref', x: 620, y: 120, w: 320, h: 54, tone: 'neutral', size: 14, text: 'reference: ' + EVAL[0].ref, label: 'reference answer' }));
          REF_CLAIMS.forEach(function (c, i) {
            out.push(S.box({ key: 'rc' + i, x: 620, y: 200 + i * 60, w: 320, h: 46, tone: 'green', size: 14, text: '✓ ' + c.t + ' — in chunk 1' }));
          });
          out.push(S.box({ key: 'score2', x: 620, y: 360, w: 320, h: 50, tone: 'orange', bold: true, mono: true, size: 16, text: 'context recall = ' + f2(CTX_R) }));
          return out;
        }
      },
      {
        chapter: 'Judging the answer',
        title: 'Correctness against the reference',
        text: '<p>Finally, the question users actually care about: is the answer <b>correct</b>? Compare its claims with the reference answer\'s claims:</p>' +
          '<ul><li>In both (true positives): 20 days, accrued monthly → <b>' + TP + '</b></li><li>Only in the answer (false positives): rollover → <b>' + FP + '</b></li><li>Only in the reference (missed): none → <b>' + FN + '</b></li></ul>' +
          '<p>precision = 2/3 = ' + f2(C_P) + ', recall = 2/2 = ' + f2(C_R) + ', F1 = 2·P·R/(P+R) = <b>' + f2(C_F1) + '</b>.</p>' +
          '<div class="note scale">Older metrics such as BLEU and ROUGE compare word overlap with the reference. They punish a correct answer that uses different words ("twenty days annually"), so modern RAG evaluation compares claims with an LLM instead.</div>',
        scene: function (S) {
          return [
            title('Claim overlap with the reference answer'),
            S.region({ key: 'va', x: 110, y: 120, w: 470, h: 240, title: 'answer claims', tone: 'green' }),
            S.region({ key: 'vr', x: 420, y: 150, w: 470, h: 180, title: 'reference claims', tone: 'neutral' }),
            S.box({ key: 'tp0', x: 440, y: 180, w: 120, h: 50, tone: 'green', size: 14, bold: true, text: '20 days' }),
            S.box({ key: 'tp1', x: 440, y: 250, w: 120, h: 50, tone: 'green', size: 14, bold: true, text: 'accrued\nmonthly' }),
            S.box({ key: 'fp0', x: 140, y: 210, w: 200, h: 60, tone: 'red', size: 14, text: 'rollover\n(false positive)' }),
            S.text({ key: 'fn0', x: 730, y: 240, anchor: 'center', text: 'nothing missed\n(0 false negatives)', size: 13.5, tone: 'muted', cls: 'center' }),
            S.box({ key: 'score', x: 500, y: 400, anchor: 'top', w: 560, h: 50, tone: 'orange', bold: true, mono: true, size: 15, text: 'P = ' + f2(C_P) + '   R = ' + f2(C_R) + '   F1 = ' + f2(C_F1) })
          ];
        }
      },
      {
        chapter: 'Judging the answer',
        title: 'Reading the metrics together',
        text: '<p>The point of separate metrics is diagnosis. Put retrieval quality (context recall) against generation quality (faithfulness) and each corner says what to fix:</p>' +
          '<ul><li><b>Both high</b>: working. Look at relevance and correctness for polish.</li>' +
          '<li><b>Recall low, faithfulness high</b>: the LLM honestly used what it got, but it got the wrong chunks. Fix <span class="c-teal">retrieval</span> — chunking, hybrid search, re-ranking.</li>' +
          '<li><b>Recall high, faithfulness low</b>: the right chunk was there and the model made things up anyway. Fix <span class="c-purple">generation</span> — the prompt ("answer only from the context"), the model, or the temperature.</li>' +
          '<li><b>Both low</b>: start with retrieval; generation cannot recover from missing context.</li></ul>' +
          '<p>Our q1 sits at recall ' + f2(CTX_R) + ', faithfulness ' + f2(FAITH) + ': a generation problem.</p>',
        scene: function (S) {
          return [
            title('Where to fix it'),
            S.text({ key: 'ax1', x: 500, y: 500, anchor: 'top', text: 'context recall (retrieval) →', size: 14, bold: true, tone: 'teal' }),
            S.text({ key: 'ax2', x: 150, y: 300, anchor: 'center', text: 'faithfulness\n(generation) ↑', size: 14, bold: true, tone: 'purple', cls: 'center' }),
            S.box({ key: 'qa', x: 240, y: 100, w: 260, h: 180, tone: 'orange', size: 14, text: 'recall low · faithful\n\nfix retrieval' }),
            S.box({ key: 'qb', x: 520, y: 100, w: 260, h: 180, tone: 'green', size: 14, text: 'recall high · faithful\n\nworking' }),
            S.box({ key: 'qc', x: 240, y: 300, w: 260, h: 180, tone: 'red', size: 14, text: 'recall low · unfaithful\n\nfix retrieval first' }),
            S.box({ key: 'qd', x: 520, y: 300, w: 260, h: 180, tone: 'purple', size: 14, text: 'recall high · unfaithful\n\nfix the prompt / model' }),
            S.token({ key: 'dot', x: 700, y: 435, anchor: 'center', text: 'q1', tone: 'accent', size: 14, bold: true, glow: true }),
            S.text({ key: 'dl', x: 800, y: 425, anchor: 'left', text: '← q1 lands here:\nrecall ' + f2(CTX_R) + ', faith ' + f2(FAITH), size: 13, tone: 'accent' })
          ];
        }
      },
      {
        chapter: 'Judging the answer',
        title: 'Test what it should not answer',
        text: '<p>One more category every evaluation set needs: questions whose answer is <b>not</b> in the documents. For example, <i>"What is the parental leave policy?"</i> — the Acme handbook does not say.</p>' +
          '<p>The retriever will still return its top 3 (it always returns something: sick leave, vacation, holidays all look loosely related). The correct behaviour is <span class="term">abstention</span>: "The handbook doesn\'t cover parental leave — please ask HR."</p>' +
          '<p>Score these questions separately: <b>abstention rate</b> = fraction of unanswerable questions where the system declined. A system that scores 0.95 faithfulness on answerable questions can still invent a parental-leave policy every time.</p>',
        scene: function (S) {
          return [
            title('An unanswerable question'),
            S.token({ key: 'q', x: 500, y: 80, anchor: 'top', text: 'What is the parental leave policy?', tone: 'accent', size: 15 }),
            S.box({ key: 'sys', x: 500, y: 140, anchor: 'top', w: 400, h: 50, tone: 'teal', size: 14, text: 'retrieved: sick leave · vacation · holidays' }),
            S.box({ key: 'bad', x: 90, y: 260, w: 380, h: 90, tone: 'red', size: 14, text: '✗ "New parents get 10 days of paid\nleave per year."\n(sick-leave number, wrong topic)', label: 'hallucinated' }),
            S.box({ key: 'good', x: 530, y: 260, w: 380, h: 90, tone: 'green', size: 14, text: '✓ "The handbook doesn\'t cover parental\nleave. Please contact HR."', label: 'abstains' }),
            S.arrow({ key: 'a1', from: 'sys', to: 'bad', tone: 'red' }),
            S.arrow({ key: 'a2', from: 'sys', to: 'good', tone: 'green' }),
            note('Aim for roughly 10–20% unanswerable questions in the evaluation set, so this failure has a number.', 430)
          ];
        }
      },

      /* ================= 4. LLM as judge ================= */
      {
        chapter: 'LLM as judge',
        title: 'Who does the grading?',
        text: '<p>Splitting claims, checking them against context, guessing questions — a human could do all of it, but not for 500 questions on every code change.</p>' +
          '<p><span class="term">LLM-as-judge</span> hands each grading task to an LLM with a strict prompt. Good judge prompts share three habits:</p>' +
          '<ul><li><b>One narrow question per call</b> ("is this claim supported?"), not "rate this answer 1–10".</li>' +
          '<li><b>Binary or small-scale outputs</b> with a written rubric, so scores are repeatable.</li>' +
          '<li><b>Structured output</b> (JSON) plus a short reason, so you can audit disagreements.</li></ul>',
        code: 'JUDGE = """You are checking a RAG answer for faithfulness.\n\nContext:\n{context}\n\nClaim: {claim}\n\nCan the claim be inferred ONLY from the context?\nAnswer in JSON: {{"supported": true|false, "reason": "<one sentence>"}}"""\n\nverdicts = [judge_llm(JUDGE.format(context=ctx, claim=c)) for c in claims]\nfaithfulness = sum(v["supported"] for v in verdicts) / len(verdicts)',
        codeTitle: 'a narrow, structured judge prompt',
        scene: function (S) {
          return [
            title('One narrow grading question per call'),
            S.box({ key: 'in1', x: 60, y: 130, w: 300, h: 60, tone: 'teal', size: 14, text: 'context (3 chunks)' }),
            S.box({ key: 'in2', x: 60, y: 220, w: 300, h: 60, tone: 'orange', size: 14, text: 'claim 3: unused days\nroll over' }),
            S.box({ key: 'judge', x: 440, y: 160, w: 200, h: 90, tone: 'purple', bold: true, size: 15, text: 'judge LLM\n+ rubric' }),
            S.code({ key: 'out', x: 700, y: 150, w: 260, h: 110, title: 'verdict', lang: 'json', code: '{\n  "supported": false,\n  "reason": "No chunk\n   mentions rollover."\n}' }),
            S.arrow({ key: 'j1', from: 'in1', to: 'judge', tone: 'teal' }),
            S.arrow({ key: 'j2', from: 'in2', to: 'judge', tone: 'orange' }),
            S.arrow({ key: 'j3', from: 'judge', to: 'out', tone: 'purple' }),
            note('Run once per claim: 3 judge calls for q1. A 500-question set with ~3 claims each is ~1,500 cheap calls.', 380)
          ];
        }
      },
      {
        chapter: 'LLM as judge',
        title: 'Judges have biases',
        text: '<p>An LLM judge is a model, with a model\'s habits. The well-documented ones:</p>' +
          '<ul><li><b>Verbosity bias</b>: longer answers get higher scores, even when padding adds nothing.</li>' +
          '<li><b>Position bias</b>: when comparing two answers, the first (or second) one shown wins more often than it should.</li>' +
          '<li><b>Self-preference</b>: a model tends to rate text written by itself, or its own family, more highly.</li>' +
          '<li><b>Leniency</b>: "mostly supported" claims get marked supported.</li></ul>' +
          '<p>Mitigations are on the right. None of them removes bias entirely — which is why the next step checks the judge against humans.</p>',
        scene: function (S) {
          var rows = [
            ['verbosity', 'grade claims, not whole answers'],
            ['position', 'swap A/B order, average both runs'],
            ['self-preference', 'judge with a different model family'],
            ['leniency', 'binary verdicts + strict rubric']
          ];
          var out = [title('Bias → mitigation')];
          rows.forEach(function (r, i) {
            out.push(S.box({ key: 'bi' + i, x: 120, y: 110 + i * 92, w: 260, h: 64, tone: 'red', size: 15, bold: true, text: r[0] }));
            out.push(S.box({ key: 'bm' + i, x: 540, y: 110 + i * 92, w: 360, h: 64, tone: 'green', size: 14, text: r[1] }));
            out.push(S.arrow({ key: 'ba' + i, from: 'bi' + i, to: 'bm' + i, tone: 'muted' }));
          });
          return out;
        }
      },
      {
        chapter: 'LLM as judge',
        title: 'Calibrate the judge against humans',
        text: '<p>Before trusting a judge, label a small sample yourself. Here a human marked ' + CM_N + ' answers as faithful or not, and the judge graded the same ' + CM_N + '. The confusion matrix shows where they agree (diagonal) and disagree.</p>' +
          '<p>Raw agreement = (' + CM[0][0] + ' + ' + CM[1][1] + ') / ' + CM_N + ' = <b>' + pct(AGREE) + '</b>. But two coin-flippers would agree ' + pct(PE) + ' of the time on a 50/50 split, so we correct for chance with <span class="term">Cohen\'s kappa</span>:</p>' +
          '<div class="formula">κ = (agree − chance) / (1 − chance) = (' + f2(AGREE) + ' − ' + f2(PE) + ') / (1 − ' + f2(PE) + ') = ' + f2(KAPPA) + '</div>' +
          '<p>κ above about 0.6 is usually considered good enough to replace hand-grading for day-to-day comparisons. Re-check whenever you change the judge model or prompt.</p>',
        scene: function (S) {
          return [
            title('Human labels vs judge labels, ' + CM_N + ' answers'),
            S.matrix({ key: 'cm', x: 300, y: 150, data: CM, cell: 110, cellH: 70, gap: 6, tone: 'neutral', cellSize: 22, rowLabels: ['human: faithful', 'human: not'], colLabels: ['judge: faithful', 'judge: not'], hl: [{ cells: [[0, 0], [1, 1]], tone: 'green' }, { cells: [[0, 1], [1, 0]], tone: 'red' }], showShape: '2 × 2' }),
            S.box({ key: 'ag', x: 650, y: 150, w: 260, h: 60, tone: 'green', bold: true, mono: true, size: 16, text: 'agreement = ' + pct(AGREE) }),
            S.box({ key: 'ch', x: 650, y: 230, w: 260, h: 60, tone: 'neutral', mono: true, size: 16, text: 'chance = ' + pct(PE) }),
            S.box({ key: 'kp', x: 650, y: 310, w: 260, h: 60, tone: 'orange', bold: true, mono: true, size: 16, text: 'κ = ' + f2(KAPPA) }),
            note('Toy labels. In practice 50–100 human-labelled examples are enough to calibrate a judge.', 460)
          ];
        }
      },
      {
        chapter: 'LLM as judge',
        title: 'You do not have to write this yourself',
        text: '<p>Every metric in this lesson ships in open-source evaluation libraries. RAGAS, for example, takes a table of (question, retrieved contexts, answer, reference) rows and returns faithfulness, answer relevance, context precision and context recall — implemented with exactly the claim-splitting and judging steps you just did by hand.</p>' +
          '<p>Others: DeepEval, TruLens, Arize Phoenix, LangSmith, and the eval tooling in LlamaIndex. They differ in dashboards and integrations, not in the core ideas.</p>' +
          '<div class="note warn">A library score is only as good as its judge model and prompt. Read what the metric actually computes before quoting it — "answer relevance" means different things in different tools.</div>',
        scene: function (S) {
          return [
            title('RAGAS: the same metrics, as a library'),
            S.code({
              key: 'code', x: 500, y: 80, anchor: 'top', w: 720, title: 'eval/ragas_eval.py', lang: 'py', hl: [12, 13],
              code: 'from ragas import evaluate, EvaluationDataset\nfrom ragas.metrics import (Faithfulness, ResponseRelevancy,\n    LLMContextPrecisionWithReference, LLMContextRecall)\n\nrows = [{\n    "user_input": "How many vacation days do new employees get?",\n    "retrieved_contexts": [c.text for c in top3],\n    "response": answer,\n    "reference": "20 days per year, accrued monthly.",\n}]  # ... one dict per question in the evaluation set\n\nresult = evaluate(EvaluationDataset.from_list(rows), metrics=[\n    Faithfulness(), ResponseRelevancy(),\n    LLMContextPrecisionWithReference(), LLMContextRecall()],\n    llm=judge_llm, embeddings=embedder)\nprint(result)   # {"faithfulness": 0.67, "answer_relevancy": 0.85, ...}'
            })
          ];
        }
      },

      /* ================= 5. the eval loop ================= */
      {
        chapter: 'The evaluation loop',
        title: 'Where test questions come from',
        text: '<p>The evaluation set is the most valuable thing in this lesson, and the hardest to build. Mix three sources:</p>' +
          '<ul><li><b>Real user questions</b> from logs — the best source, because they are phrased the way people actually ask.</li>' +
          '<li><b>Synthetic questions</b>: give an LLM one chunk and ask it to write a question that chunk answers. You get the gold chunk for free. Filter out questions that are too easy (copied wording).</li>' +
          '<li><b>Hand-written edge cases</b>: exact codes and amounts (q5), follow-ups, unanswerable questions, questions needing two chunks.</li></ul>' +
          '<p>Have a human check every gold label and reference answer. A wrong label silently punishes the right behaviour.</p>',
        scene: function (S) {
          return [
            title('Three sources → one evaluation set'),
            S.box({ key: 's1', x: 80, y: 120, w: 240, h: 76, tone: 'accent', size: 14, text: 'real user questions\n(logs, support tickets)' }),
            S.box({ key: 's2', x: 380, y: 120, w: 240, h: 76, tone: 'purple', size: 14, text: 'synthetic: LLM writes\na question per chunk' }),
            S.box({ key: 's3', x: 680, y: 120, w: 240, h: 76, tone: 'orange', size: 14, text: 'edge cases written\nby hand' }),
            S.box({ key: 'hc', x: 500, y: 270, anchor: 'top', w: 300, h: 56, tone: 'yellow', size: 14, bold: true, text: 'human review of every label' }),
            S.doc({ key: 'set', x: 500, y: 390, anchor: 'top', w: 260, h: 110, icon: '📋', title: 'eval_set.jsonl', lines: ['question, gold_chunks, reference', '…  ~100 → 1,000 rows'], tone: 'green' }),
            S.arrow({ key: 'a1', from: 's1@bottom', to: 'hc@top', tone: 'muted' }),
            S.arrow({ key: 'a2', from: 's2', to: 'hc', tone: 'muted' }),
            S.arrow({ key: 'a3', from: 's3@bottom', to: 'hc@top', tone: 'muted' }),
            S.arrow({ key: 'a4', from: 'hc', to: 'set', tone: 'green' })
          ];
        }
      },
      {
        chapter: 'The evaluation loop',
        title: 'The scoreboard',
        text: '<p>Now run every candidate configuration over the whole set and put the numbers in one table. Retrieval columns are computed from the grids in chapter 2; faithfulness and latency are toy measurements.</p>' +
          '<p>The decision is now explicit. Going from plain dense to hybrid + re-rank buys +' + Math.round((recallAt('rerank', 3) - recallAt('dense', 3)) * 100) + ' points of recall@3 and +' + Math.round((FAITH_BY.rerank - FAITH_BY.dense) * 100) + ' points of faithfulness for +' + (LAT_BY.rerank - LAT_BY.dense) + ' ms. The re-ranker on its own adds no recall@3 here (hybrid already found everything) but lifts MRR from ' + f3(mrr('hybrid')) + ' to ' + f3(mrr('rerank')) + ' for +' + (LAT_BY.rerank - LAT_BY.hybrid) + ' ms. For an HR assistant that is an easy yes; for autocomplete it might not be.</p>' +
          '<div class="note key">Change one thing at a time, and always compare on the same evaluation set. Otherwise you cannot tell which change caused which number.</div>',
        scene: function (S) {
          var data = CONFIGS.map(function (c) { return [f2(recallAt(c, 3)), f3(mrr(c)), f2(FAITH_BY[c]), LAT_BY[c] + ' ms']; });
          return [
            title('Every configuration, same 5 questions'),
            S.matrix({ key: 'sb', x: 330, y: 140, data: data, cell: 120, cellH: 52, gap: 6, tone: 'neutral', cellSize: 16, rowLabels: CONFIGS.map(function (c) { return CNAME[c]; }), colLabels: ['recall@3', 'MRR', 'faithfulness', 'p50 latency'], hl: [{ rows: [2], tone: 'green' }, { cells: [[2, 3]], tone: 'orange' }], showShape: '3 configs × 4 metrics' }),
            note('Green row: best quality. Orange cell: what it costs.', 400)
          ];
        }
      },
      {
        chapter: 'The evaluation loop',
        title: 'Evaluation in CI: catch regressions',
        text: '<p>Once the scoreboard exists, wire it into your build. Every pull request that touches the prompt, the chunker, the embedding model or the retriever re-runs the evaluation set and compares with the main branch.</p>' +
          '<p>Here a change to the chunk size dropped recall@3 from ' + f2(recallAt('rerank', 3)) + ' to ' + f2(recallAt('dense', 3)) + '. That is a <span class="term">regression</span>, and the check fails before any user sees it.</p>' +
          '<div class="note warn">With 5 questions, one question flipping moves recall by 0.20. Set thresholds with your set size in mind — on 500 questions, a 2-point drop is real; on 20 it is noise.</div>',
        code: 'base = run_eval(main_branch_pipeline, eval_set)\nnew  = run_eval(this_branch_pipeline, eval_set)\n\nfor metric in ["recall@3", "mrr", "faithfulness"]:\n    drop = base[metric] - new[metric]\n    assert drop <= 0.02, f"{metric} regressed by {drop:.2f}"',
        codeTitle: 'a regression gate',
        scene: function (S) {
          return [
            title('Pull request → re-run the eval → compare'),
            S.box({ key: 'pr', x: 60, y: 160, w: 200, h: 70, tone: 'accent', size: 14, bold: true, text: 'PR: chunk size\n500 → 1500' }),
            S.box({ key: 'run', x: 330, y: 160, w: 220, h: 70, tone: 'yellow', size: 14, bold: true, text: 'run eval set\n(main vs PR)' }),
            S.box({ key: 'm1', x: 620, y: 120, w: 320, h: 50, tone: 'green', mono: true, size: 14, text: 'main:  recall@3 = ' + f2(recallAt('rerank', 3)) }),
            S.box({ key: 'm2', x: 620, y: 220, w: 320, h: 50, tone: 'red', mono: true, size: 14, text: 'PR:    recall@3 = ' + f2(recallAt('dense', 3)) }),
            S.box({ key: 'gate', x: 620, y: 330, w: 320, h: 60, tone: 'red', bold: true, size: 15, text: '✗ check failed: recall@3\nregressed by ' + f2(recallAt('rerank', 3) - recallAt('dense', 3)) }),
            S.arrow({ key: 'a1', from: 'pr', to: 'run', tone: 'accent' }),
            S.arrow({ key: 'a2', from: 'run', to: 'm1', tone: 'muted' }),
            S.arrow({ key: 'a3', from: 'run', to: 'm2', tone: 'muted' }),
            S.arrow({ key: 'a4', from: 'm2', to: 'gate', tone: 'red' })
          ];
        }
      },
      {
        chapter: 'The evaluation loop',
        title: 'Close the loop with production',
        text: '<p>Offline evaluation tests the questions you thought of. Production shows you the ones you did not. Log every request — question, retrieved chunk IDs, answer — and watch cheap signals:</p>' +
          '<ul><li>thumbs up / down and "that\'s wrong" replies;</li><li>abstention rate ("I don\'t know" answers), and questions where the best re-ranker score was low;</li><li>a sampled faithfulness score from the judge on, say, 1% of live traffic.</li></ul>' +
          '<p>Then <b>feed failures back</b>: every thumbs-down, once a human labels it, becomes a new row in the evaluation set. Over months, the set grows into a precise map of where your system is weak.</p>' +
          '<div class="note scale">Mature teams treat the evaluation set like a test suite: versioned in git, reviewed, and growing with every incident.</div>',
        scene: function (S) {
          return [
            title('Offline eval ⇄ production'),
            S.box({ key: 'set', x: 120, y: 140, w: 220, h: 70, tone: 'green', bold: true, size: 15, text: 'evaluation set' }),
            S.box({ key: 'ship', x: 660, y: 140, w: 220, h: 70, tone: 'purple', bold: true, size: 15, text: 'RAG in production' }),
            S.box({ key: 'logs', x: 660, y: 340, w: 220, h: 70, tone: 'yellow', bold: true, size: 15, text: 'logs + feedback\n👍 👎  abstentions' }),
            S.box({ key: 'lab', x: 120, y: 340, w: 220, h: 70, tone: 'orange', bold: true, size: 15, text: 'human labels\nthe failures' }),
            S.arrow({ key: 'a1', from: 'set', to: 'ship', tone: 'green', flow: true, label: 'measure → ship' }),
            S.arrow({ key: 'a2', from: 'ship', to: 'logs', tone: 'purple', flow: true }),
            S.arrow({ key: 'a3', from: 'logs', to: 'lab', tone: 'yellow', flow: true, label: 'sample failures' }),
            S.arrow({ key: 'a4', from: 'lab', to: 'set', tone: 'orange', flow: true, label: 'new rows', labelDx: 40 })
          ];
        }
      }
    ],

    summary: [
      'Evaluate the two halves separately: <b>retrieval</b> (was the right chunk in the prompt?) and <b>generation</b> (did the answer stick to it?). One end-to-end score hides where the fault is.',
      'An <b>evaluation set</b> pairs each test question with its gold chunk(s) and a reference answer. Include edge cases and unanswerable questions.',
      '<b>recall@k</b> (gold chunk in the top k?) is the ceiling on answer quality; <b>precision@k</b> measures noise; <b>MRR</b> averages 1/rank and rewards putting the right chunk first.',
      '<b>Faithfulness</b> = supported claims / all claims. It catches hallucination even when the invented claim happens to be true.',
      'Answer relevance, context precision, context recall and correctness complete the picture; the recall × faithfulness grid tells you whether to fix retrieval or generation.',
      '<b>LLM-as-judge</b> makes this cheap enough for CI, but has biases: use narrow binary questions and check agreement with human labels (Cohen\'s κ) before trusting it.'
    ],

    quiz: [
      {
        q: 'For three questions the gold chunk is at rank 1, rank 3 and missing from the top 5. What is the MRR?',
        options: ['0.33', '0.44', '0.67', '1.33'],
        answer: 1,
        why: 'Reciprocal ranks are 1, 1/3 and 0. Their mean is (1 + 0.333 + 0) / 3 = 0.444.'
      },
      {
        q: 'You raise k from 3 to 10. What usually happens to recall@k and precision@k?',
        options: ['Both rise', 'Recall rises, precision falls', 'Recall falls, precision rises', 'Neither changes'],
        answer: 1,
        why: 'A bigger k can only catch more gold chunks, so recall never goes down. But most of the extra slots are not gold, so the fraction that is gold — precision — drops.'
      },
      {
        q: 'Context recall is 1.0 but faithfulness is 0.4. Where should you look first?',
        options: ['The chunker', 'The embedding model', 'The generation side: the prompt, the model or the temperature', 'Add more documents to the index'],
        answer: 2,
        why: 'Context recall 1.0 means everything needed was in the prompt. Low faithfulness means the LLM still wrote claims the context does not support, so the problem is in generation.'
      },
      {
        q: 'The answer claims "unused days roll over", which is true at Acme but appears in no retrieved chunk. How does faithfulness treat it?',
        options: ['Supported, because it is true', 'Unsupported, because it cannot be traced to the context', 'Ignored, because faithfulness only checks numbers', 'It depends on the reference answer'],
        answer: 1,
        why: 'Faithfulness checks claims against the retrieved context, not against the world. An untraceable claim is a hallucination even when it is lucky, because next time it may not be true.'
      },
      {
        q: 'Your LLM judge agrees with human labels 90% of the time on a set that is 50% faithful, 50% not. Why also compute Cohen\'s kappa?',
        options: ['Kappa is required by RAGAS', 'Raw agreement includes agreement that would happen by chance; kappa corrects for it', 'Kappa measures latency', 'Agreement cannot be computed on binary labels'],
        answer: 1,
        why: 'Two random raters would agree 50% of the time on a 50/50 split. Kappa = (0.90 − 0.50) / (1 − 0.50) = 0.80 shows how much better than chance the judge is.'
      }
    ]
  });
})();
