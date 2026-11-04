/* RAG 04 — Vector Databases & ANN Search.
   A 2-D toy map of 16 chunk vectors. Flat search, IVF (k-means cells + nprobe)
   and HNSW (layered neighbour graph + greedy walk) are all computed below
   from the same points, so every number on screen is real. */

(function () {
  'use strict';

  /* ---------------- the toy map ---------------- */
  /* 2-D stand-ins for chunk embeddings. Picture them as normalised vectors
     squashed onto a page: near = similar meaning. */
  var P = [
    { n: 'vacation', x: 8.2, y: 2.0, src: 'handbook.pdf' },
    { n: 'sick leave', x: 6.4, y: 3.4, src: 'handbook.pdf' },
    { n: 'holidays', x: 9.0, y: 3.2, src: 'handbook.pdf' },
    { n: 'parental leave', x: 8.6, y: 1.0, src: 'handbook.pdf' },
    { n: 'expenses', x: 2.0, y: 2.0, src: 'handbook.pdf' },
    { n: 'payroll', x: 1.2, y: 3.0, src: 'handbook.pdf' },
    { n: 'travel', x: 3.0, y: 1.2, src: 'handbook.pdf' },
    { n: 'bonus', x: 2.4, y: 3.4, src: 'handbook.pdf' },
    { n: 'laptop', x: 2.0, y: 8.0, src: 'it-policy.md' },
    { n: 'VPN', x: 3.2, y: 8.6, src: 'it-policy.md' },
    { n: 'passwords', x: 1.4, y: 7.0, src: 'it-policy.md' },
    { n: 'remote work', x: 4.0, y: 7.2, src: 'it-policy.md' },
    { n: 'dress code', x: 5.2, y: 5.2, src: 'handbook.pdf' },
    { n: 'parking', x: 4.4, y: 4.4, src: 'handbook.pdf' },
    { n: 'canteen', x: 6.0, y: 6.0, src: 'handbook.pdf' },
    { n: 'badge', x: 5.4, y: 4.0, src: 'handbook.pdf' }
  ];
  var N = P.length;
  var Q = { x: 7.4, y: 2.4 };        /* "How many vacation days do new employees get?" */
  var QTEXT = 'How many vacation days do new employees get?';
  var VAC = 0, SICK = 1;

  /* label offsets [dx, dy, anchor] so the 16 names do not collide */
  var LB = {
    'parking': [-10, 0, 'right'], 'payroll': [-10, 0, 'right'], 'passwords': [-10, 0, 'right'],
    'sick leave': [0, 11, 'top'], 'holidays': [0, -12, 'bottom'], 'parental leave': [-10, 0, 'right'],
    'vacation': [0, 11, 'top'], 'badge': [-10, 0, 'right'], 'laptop': [-10, 0, 'right']
  };

  /* ---------------- maths ---------------- */
  function d(a, b) { return Math.sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)); }
  function f(v, k) { return v.toFixed(k == null ? 2 : k); }
  var DQ = P.map(function (p) { return d(p, Q); });
  var RANK = P.map(function (_, i) { return i; }).sort(function (a, b) { return DQ[a] - DQ[b]; });
  var TRUE2 = RANK.slice(0, 2);

  /* ---- k-means for IVF (nlist = 4) ---- */
  var C0 = [{ x: 2, y: 2 }, { x: 2, y: 8 }, { x: 8, y: 2 }, { x: 6, y: 6 }];
  function assign(C) {
    return P.map(function (p) {
      var b = 0;
      for (var j = 1; j < C.length; j++) if (d(p, C[j]) < d(p, C[b])) b = j;
      return b;
    });
  }
  function update(A, C) {
    return C.map(function (c, j) {
      var m = P.filter(function (_, i) { return A[i] === j; });
      if (!m.length) return c;
      return { x: m.reduce(function (s, p) { return s + p.x; }, 0) / m.length, y: m.reduce(function (s, p) { return s + p.y; }, 0) / m.length };
    });
  }
  var KM = [{ C: C0, A: assign(C0) }];
  (function () {
    for (var it = 0; it < 10; it++) {
      var last = KM[KM.length - 1];
      var C = update(last.A, last.C), A = assign(C);
      KM.push({ C: C, A: A });
      if (A.join() === last.A.join()) break;
    }
  })();
  var FIN = KM[KM.length - 1];            /* converged centroids + assignment */
  var CELLNAME = ['money', 'IT', 'time off', 'office'];
  var CELLTONE = ['yellow', 'pink', 'teal', 'purple'];
  var LISTS = [0, 1, 2, 3].map(function (j) { return P.map(function (_, i) { return i; }).filter(function (i) { return FIN.A[i] === j; }); });
  var DC = FIN.C.map(function (c) { return d(c, Q); });
  var CORDER = [0, 1, 2, 3].sort(function (a, b) { return DC[a] - DC[b]; });
  function ivf(nprobe) {
    var cells = CORDER.slice(0, nprobe), cand = [];
    cells.forEach(function (c) { cand = cand.concat(LISTS[c]); });
    cand.sort(function (a, b) { return DQ[a] - DQ[b]; });
    var top = cand.slice(0, 2);
    var hit = top.filter(function (i) { return TRUE2.indexOf(i) >= 0; }).length;
    return { cells: cells, cand: cand, top: top, recall: hit / 2, work: 4 + cand.length };
  }

  /* ---- HNSW-style graph ---- */
  function knnEdges(ids, k) {
    var seen = {}, out = [];
    ids.forEach(function (i) {
      ids.filter(function (j) { return j !== i; })
        .sort(function (a, b) { return d(P[i], P[a]) - d(P[i], P[b]); })
        .slice(0, k).forEach(function (j) {
          var a = Math.min(i, j), b = Math.max(i, j), key = a + '_' + b;
          if (!seen[key]) { seen[key] = 1; out.push([a, b]); }
        });
    });
    return out;
  }
  function nbrs(edges, i) {
    return edges.filter(function (e) { return e[0] === i || e[1] === i; }).map(function (e) { return e[0] === i ? e[1] : e[0]; });
  }
  function greedy(edges, start) {
    var cur = start, path = [cur], evals = 1;
    for (;;) {
      var best = cur, nb = nbrs(edges, cur);
      evals += nb.length;
      nb.forEach(function (j) { if (DQ[j] < DQ[best]) best = j; });
      if (best === cur) break;
      cur = best; path.push(cur);
    }
    return { path: path, evals: evals };
  }
  var ALL = P.map(function (_, i) { return i; });
  var ENTRY = 8;                                  /* laptop: the entry point */
  var L2N = [8, 14], L1N = [8, 14, 4, 13, 0, 11];
  var L0E = knnEdges(ALL, 3), L1E = knnEdges(L1N, 2), L2E = [[8, 14]];
  var FLATWALK = greedy(L0E, ENTRY);
  var W2 = greedy(L2E, ENTRY);
  var W1 = greedy(L1E, W2.path[W2.path.length - 1]);
  var W0 = greedy(L0E, W1.path[W1.path.length - 1]);

  /* ---------------- drawing ---------------- */
  var OX = 40, OY = 90, PW = 500, PH = 480;
  function X(v) { return 60 + v * 46; }
  function Y(v) { return 550 - v * 44; }

  function title(t) {
    return LV.S.text({ key: 'ttl', x: 500, y: 26, anchor: 'top', text: t, size: 21, bold: true, tone: 'neutral', cls: 'center' });
  }
  function side(t, y, tone) {
    return LV.S.text({ key: 'side', x: 775, y: y || 420, anchor: 'top', w: 380, cls: 'wrap center', size: 14, tone: tone || 'muted', text: t });
  }

  /* Voronoi cells by clipping the square with half-planes */
  function clip(poly, a, b, c) {           /* keep a*x + b*y <= c */
    var out = [];
    for (var i = 0; i < poly.length; i++) {
      var p = poly[i], q = poly[(i + 1) % poly.length];
      var fp = a * p[0] + b * p[1] - c, fq = a * q[0] + b * q[1] - c;
      if (fp <= 0) out.push(p);
      if ((fp < 0 && fq > 0) || (fp > 0 && fq < 0)) {
        var t = fp / (fp - fq);
        out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
      }
    }
    return out;
  }
  function cellPoly(C, j) {
    var poly = [[0, 0], [10, 0], [10, 10], [0, 10]];
    for (var k = 0; k < C.length; k++) {
      if (k === j) continue;
      poly = clip(poly, 2 * (C[k].x - C[j].x), 2 * (C[k].y - C[j].y),
        C[k].x * C[k].x + C[k].y * C[k].y - C[j].x * C[j].x - C[j].y * C[j].y);
    }
    return poly;
  }

  function axesSvg(cells, strong) {
    var s = '<svg width="' + PW + '" height="' + PH + '" viewBox="0 0 ' + PW + ' ' + PH + '">';
    s += '<rect x="' + (X(0) - OX) + '" y="' + (Y(10) - OY) + '" width="' + (X(10) - X(0)) + '" height="' + (Y(0) - Y(10)) + '" fill="none" stroke="var(--border)" stroke-width="1.2" rx="4"/>';
    if (cells) {
      for (var j = 0; j < cells.length; j++) {
        var pts = cellPoly(cells, j).map(function (p) { return (X(p[0]) - OX).toFixed(1) + ',' + (Y(p[1]) - OY).toFixed(1); }).join(' ');
        var on = !strong || strong.indexOf(j) >= 0;
        s += '<polygon points="' + pts + '" fill="rgb(var(--t-' + CELLTONE[j] + '-rgb) / ' + (on ? (strong ? 0.2 : 0.1) : 0.03) + ')" stroke="var(--t-' + CELLTONE[j] + ')" stroke-width="1.2" stroke-dasharray="5 4"/>';
      }
    }
    return s + '</svg>';
  }

  /* o: { cells: C[], assign: A[], strong: [cells], hl: [idx], tone, good: [idx], dimIdx: fn(i)->bool,
          query, qFrom, centroids, edges: [[a,b]], edgeTone, path: [idx], pathTone, rays } */
  function map(o) {
    o = o || {};
    var S = LV.S, out = [];
    out.push(S.html({ key: 'axes', x: OX, y: OY, w: PW, h: PH, html: axesSvg(o.cells, o.strong), allowOverlap: true }));
    for (var i = 0; i < N; i++) {
      var tone = 'teal';
      if (o.assign) tone = CELLTONE[o.assign[i]];
      if (o.hl && o.hl.indexOf(i) >= 0) tone = o.hlTone || 'orange';
      if (o.good && o.good.indexOf(i) >= 0) tone = 'green';
      var dim = o.dimIdx ? o.dimIdx(i) : false;
      out.push(S.box({ key: 'p' + i, x: X(P[i].x), y: Y(P[i].y), w: 13, h: 13, anchor: 'center', text: '', tone: tone, style: 'border-radius:50%;padding:0', dim: dim, allowOverlap: true, glow: o.glowIdx === i }));
      var L = LB[P[i].n] || [10, 0, 'left'];
      out.push(S.text({ key: 'l' + i, x: X(P[i].x) + L[0], y: Y(P[i].y) + L[1], anchor: L[2], text: P[i].n, size: 12, tone: tone === 'teal' ? 'muted' : tone, dim: dim, allowOverlap: true, bold: (o.hl && o.hl.indexOf(i) >= 0) || (o.good && o.good.indexOf(i) >= 0) }));
    }
    if (o.centroids) {
      for (var j = 0; j < o.centroids.length; j++) {
        var c = o.centroids[j];
        out.push(S.box({ key: 'cen' + j, x: X(c.x), y: Y(c.y), w: 20, h: 20, anchor: 'center', text: '✚', size: 12, bold: true, tone: 'purple', style: 'padding:0;border-radius:4px', allowOverlap: true, pulse: o.pulseCen, dim: o.strong && o.strong.indexOf(j) < 0 }));
      }
    }
    if (o.query) {
      out.push(S.box({ key: 'pq', x: X(Q.x), y: Y(Q.y), w: 16, h: 16, anchor: 'center', text: '', tone: 'accent', style: 'border-radius:50%;padding:0', glow: true, from: o.qFrom, allowOverlap: true }));
      out.push(S.text({ key: 'lq', x: X(Q.x) - 12, y: Y(Q.y), anchor: 'right', text: 'question', size: 12.5, bold: true, tone: 'accent', allowOverlap: true }));
    }
    if (o.edges) {
      o.edges.forEach(function (e) {
        out.push(S.arrow({ key: 'e' + e[0] + '_' + e[1], from: 'p' + e[0] + '@center', to: 'p' + e[1] + '@center', head: false, gap: 7, tone: o.edgeTone || 'muted', width: 1.4 }));
      });
    }
    if (o.path) {
      for (var h = 0; h + 1 < o.path.length; h++) {
        out.push(S.arrow({ key: 'hop' + h, from: 'p' + o.path[h] + '@center', to: 'p' + o.path[h + 1] + '@center', tone: o.pathTone || 'orange', width: 3, gap: 9, delay: h * 250 }));
      }
    }
    if (o.rays) {
      o.rays.forEach(function (i) {
        out.push(S.arrow({ key: 'ray' + i, from: 'pq@center', to: 'p' + i + '@center', head: false, dashed: true, tone: 'orange', width: 1.2, gap: 8, delay: i * 25 }));
      });
    }
    return out;
  }
  function names(list) { return list.map(function (i) { return P[i].n; }).join(', '); }

  LV.create({
    title: 'Vector Databases & ANN Search',

    glossary: {
      'vector database': 'A database built to store embedding vectors (plus their text and metadata) and to answer "which stored vectors are nearest to this one?" quickly.',
      'nearest neighbour search': 'Finding the stored vectors closest to a query vector. k-nearest-neighbour (k-NN) search returns the k closest.',
      'flat search': 'Exact nearest-neighbour search by brute force: compute the distance to every stored vector and keep the best. Always correct, slow at scale.',
      'ANN': 'Approximate Nearest Neighbour search: find vectors that are very probably the nearest, by looking at only a small part of the data.',
      'index': 'An extra data structure built over the vectors so that searches do not need to look at all of them.',
      'recall@k': 'Of the true k nearest neighbours, the fraction the approximate search actually returned. 1.0 = it found all of them.',
      'IVF': 'Inverted File index: cluster the vectors into cells with k-means, and at query time search only the cells nearest to the query.',
      'k-means': 'A clustering algorithm: place k centre points, assign each vector to its nearest centre, move each centre to the mean of its vectors, repeat until nothing changes.',
      'centroid': 'The centre point of a cluster — the average of all vectors assigned to it.',
      'inverted list': 'For one IVF cell, the list of ids of all vectors that live in that cell.',
      'nprobe': 'How many of the nearest IVF cells are searched for each query. Higher = better recall, slower search.',
      'nlist': 'How many cells (clusters) an IVF index splits the vectors into.',
      'HNSW': 'Hierarchical Navigable Small World: a graph index where each vector is linked to nearby vectors, with sparse "express" layers on top for long jumps.',
      'greedy search': 'Walk a graph by always moving to the neighbour closest to the target, stopping when no neighbour is closer.',
      'efSearch': 'HNSW search-time setting: how many candidates to keep while walking the graph. Higher = better recall, slower.',
      'M': 'HNSW build-time setting: how many neighbours each node links to. Higher = better recall, more memory.',
      'metadata': 'Extra fields stored with each vector — source file, page, date, department — that can be used to filter results.',
      'upsert': 'Insert a record, or overwrite it if a record with the same id already exists.',
      'product quantization': 'A compression trick: split each vector into small pieces and replace each piece by the id of its nearest code-book entry, shrinking vectors 10–100×.'
    },

    steps: [
      /* ============ chapter 1: why a database ============ */
      {
        chapter: 'Why a database?',
        title: 'Where lesson 03 left us',
        text: '<p>In the last lesson we scored the question against <b>every</b> chunk with cosine similarity, then kept the top 2: ' +
          '<span class="c-green">vacation</span> and <span class="c-green">sick leave</span>.</p>' +
          '<p>That is called <span class="term">flat search</span>: look at everything, keep the best. With 6 chunks it is instant. ' +
          'This lesson asks what happens when there are millions, and how a <span class="term">vector database</span> copes.</p>',
        scene: function (S) {
          return [
            title('Flat search: score everything, keep the best'),
            S.box({ key: 'q', x: 60, y: 160, w: 330, h: 60, text: QTEXT, tone: 'accent', size: 15, bold: true, cls: 'wrap', label: 'question' }),
            S.box({ key: 'n6', x: 60, y: 290, w: 330, h: 60, text: '6 chunks  →  6 dot products', tone: 'green', size: 16, bold: true, mono: true }),
            S.box({ key: 'r1', x: 560, y: 160, w: 380, h: 52, text: '1. vacation — 0.997', tone: 'green', size: 16, bold: true }),
            S.box({ key: 'r2', x: 560, y: 230, w: 380, h: 52, text: '2. sick leave — 0.986', tone: 'green', size: 16, bold: true }),
            S.arrow({ key: 'a1', from: 'q', to: 'r1', tone: 'muted' }),
            side('Results from lesson 03 (cosine similarity, top-k = 2).', 320)
          ];
        }
      },
      {
        chapter: 'Why a database?',
        title: 'Now scale it up',
        text: '<p>A real company knowledge base: wikis, tickets, contracts, chat logs. Say <b>10 million</b> chunks, embedded with a 1536-dimension model.</p>' +
          '<div class="formula">10,000,000 × 1536 × 4 bytes = 61.4 GB</div>' +
          '<div class="formula">10,000,000 × 1536 = 15.4 billion multiply-adds per question</div>' +
          '<p>Just reading 61 GB from memory takes seconds. Multiply by hundreds of users per minute and flat search is out.</p>' +
          '<div class="note scale">Production systems hold anything from a few thousand to billions of vectors. Web-scale search engines and large chat products sit at the billions end.</div>',
        scene: function (S) {
          return [
            title('10 million chunks × 1536 dimensions'),
            S.box({ key: 'n6', x: 60, y: 140, w: 330, h: 60, text: '10,000,000 chunk vectors', tone: 'teal', size: 16, bold: true, mono: true }),
            S.box({ key: 'mem', x: 60, y: 240, w: 330, h: 60, text: '61.4 GB of float32', tone: 'orange', size: 16, bold: true, mono: true, label: 'memory' }),
            S.box({ key: 'ops', x: 60, y: 350, w: 330, h: 60, text: '15.4 G multiply-adds', tone: 'orange', size: 16, bold: true, mono: true, label: 'work per question' }),
            S.box({ key: 'r1', x: 560, y: 160, w: 380, h: 120, text: 'Flat search reads every vector on every question.\n\nAt this size that is seconds, not milliseconds.', tone: 'red', size: 15, bold: true, cls: 'wrap' }),
            side('A chat user expects the whole answer — retrieval and generation — in a second or two. Retrieval gets a few tens of milliseconds of that.', 330)
          ];
        }
      },
      {
        chapter: 'Why a database?',
        title: 'The trade: exact for fast',
        text: '<p>The way out is <span class="term">ANN</span> — <b>approximate</b> nearest neighbour search. Build an <span class="term">index</span> ahead of time so that a query only has to look at a small, well-chosen part of the data.</p>' +
          '<p>The price: occasionally a true neighbour is missed. We measure that with <span class="term">recall@k</span> — of the true top k, how many did we get? Good indexes reach 0.95–0.99 while touching under 1% of the vectors.</p>' +
          '<div class="note analogy">A library does not make you read every book. Books are shelved by topic, so you walk to the right section and browse there. Once in a while the perfect book is shelved one aisle over — that is a recall miss.</div>',
        scene: function (S) {
          return [
            title('Exact but slow  vs  approximate but fast'),
            S.region({ key: 'rf', x: 60, y: 110, w: 400, h: 330, title: 'flat (exact)', tone: 'muted' }),
            S.region({ key: 'ra', x: 540, y: 110, w: 400, h: 330, title: 'ANN index', tone: 'green' }),
            S.box({ key: 'f1', x: 260, y: 200, w: 300, h: 54, anchor: 'center', text: 'looks at 100% of vectors', tone: 'muted', bold: true }),
            S.box({ key: 'f2', x: 260, y: 290, w: 300, h: 54, anchor: 'center', text: 'recall = 1.00', tone: 'muted', bold: true, mono: true }),
            S.box({ key: 'f3', x: 260, y: 380, w: 300, h: 54, anchor: 'center', text: 'seconds per query', tone: 'red', bold: true }),
            S.box({ key: 'a1', x: 740, y: 200, w: 300, h: 54, anchor: 'center', text: 'looks at < 1% of vectors', tone: 'green', bold: true }),
            S.box({ key: 'a2', x: 740, y: 290, w: 300, h: 54, anchor: 'center', text: 'recall ≈ 0.95 – 0.99', tone: 'orange', bold: true, mono: true }),
            S.box({ key: 'a3', x: 740, y: 380, w: 300, h: 54, anchor: 'center', text: 'milliseconds per query', tone: 'green', bold: true }),
            S.text({ key: 'n', x: 500, y: 480, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 14, text: 'This lesson shows the two most common indexes — IVF and HNSW — on a small map where every distance is visible.' })
          ];
        }
      },

      /* ============ chapter 2: what is stored ============ */
      {
        chapter: 'What is stored',
        title: 'A record is more than a vector',
        text: '<p>A vector database stores one <b>record</b> per chunk. The vector alone is useless to the LLM — it cannot read numbers — so the record carries:</p>' +
          '<ul><li><b>id</b> — to update or delete the chunk later.</li>' +
          '<li><b>vector</b> — what search runs on.</li>' +
          '<li><b>text</b> — what actually gets pasted into the prompt.</li>' +
          '<li><span class="term">metadata</span> — source, page, date… for filtering and citations.</li></ul>',
        scene: function (S) {
          return [
            title('One record per chunk'),
            S.box({ key: 'rid', x: 80, y: 140, w: 200, h: 56, text: 'chunk-0007', tone: 'neutral', mono: true, bold: true, label: 'id' }),
            S.vector({ key: 'rv', x: 330, y: 130, values: [0.031, -0.112, 0.067, 0.009], cell: 72, cellH: 36, digits: 3, tone: 'teal', label: 'vector (1536 numbers, 4 shown)', showShape: '1536' }),
            S.box({ key: 'rt', x: 80, y: 270, w: 560, h: 60, text: 'New employees receive 20 days of paid vacation per year, accrued monthly.', tone: 'teal', size: 14, cls: 'wrap', label: 'text' }),
            S.code({ key: 'rm', x: 80, y: 380, w: 560, h: 110, title: 'metadata', lang: 'json', code: '{"source": "handbook.pdf", "page": 2,\n "section": "Time off", "updated": "2026-01-15"}' }),
            S.box({ key: 'why', x: 700, y: 170, w: 260, h: 260, text: 'Search uses the vector.\n\nThe LLM gets the text.\n\nFilters and citations use the metadata.', tone: 'orange', size: 15, bold: true, cls: 'wrap' })
          ];
        }
      },
      {
        chapter: 'What is stored',
        title: 'Two operations: upsert and query',
        text: '<p>Almost everything you do with a vector database is one of two calls:</p>' +
          '<ul><li><span class="term">upsert</span> — add records (or overwrite ones with the same id). Done offline when documents are ingested or change.</li>' +
          '<li><b>query</b> — give a vector and <code>k</code>, get back the k nearest records with their scores. Done on every question.</li></ul>' +
          '<p>The code on the stage uses Chroma, a small open-source vector database. Others look almost the same.</p>',
        scene: function (S) {
          return [
            title('upsert once, query on every question'),
            S.code({
              key: 'cd', x: 60, y: 90, w: 880, h: 330, title: 'rag/store.py', lang: 'py', hl: [5, 6, 7, 8, 11, 12],
              code: 'import chromadb\nclient = chromadb.PersistentClient(path="./db")\ncol = client.get_or_create_collection("handbook", metadata={"hnsw:space": "cosine"})\n\ncol.upsert(ids=["chunk-0007", "chunk-0008"],\n           embeddings=[vac_vec, sick_vec],\n           documents=[vac_text, sick_text],\n           metadatas=[{"source": "handbook.pdf", "page": 2}, {"source": "handbook.pdf", "page": 2}])\n\n# ... at question time ...\nres = col.query(query_embeddings=[q_vec], n_results=2)\nprint(res["documents"][0])   # [vac_text, sick_text]'
            }),
            S.text({ key: 'n', x: 500, y: 450, anchor: 'top', w: 800, cls: 'wrap center neutraltext', size: 14, text: '"hnsw:space": "cosine" picks the similarity metric from lesson 03, and hints at the index Chroma builds underneath — HNSW, the second half of this lesson.' })
          ];
        }
      },
      {
        chapter: 'What is stored',
        title: 'Our toy map: 16 chunks in 2-D',
        text: '<p>To watch an index work we need to see every vector. So here are <b>16 chunk vectors</b> drawn as points on a page — the handbook and <code>it-policy.md</code>.</p>' +
          '<p>Near points mean similar chunks, exactly as in lesson 03. Time-off chunks sit bottom-right, IT chunks top-left, money bottom-left, office life in the middle.</p>' +
          '<div class="note warn">Real vectors have hundreds of dimensions, not 2. Everything below works the same way in 1536-D — you just cannot draw it. We use plain straight-line distance here; on normalised vectors that ranks exactly like cosine (lesson 03).</div>',
        scene: function (S) {
          return [title('16 chunk vectors (2-D stand-ins)'), map(),
            side('Each dot is one record\'s vector. The labels are the chunk topics.', 200)];
        }
      },

      /* ============ chapter 3: flat search ============ */
      {
        chapter: 'Flat search',
        title: 'The question lands on the map',
        text: '<p>Embed the question and it becomes one more point: <span class="c-accent">(' + Q.x + ', ' + Q.y + ')</span>, in among the time-off chunks.</p>' +
          '<p>The job is the same as always: find the <b>2 nearest</b> points.</p>',
        scene: function (S) {
          return [title('Find the 2 points nearest the question'), map({ query: true }),
            S.box({ key: 'qq', x: 590, y: 150, w: 370, h: 60, text: QTEXT, tone: 'accent', size: 14, bold: true, cls: 'wrap', label: 'question' })];
        }
      },
      {
        chapter: 'Flat search',
        title: 'Flat search measures all 16 distances',
        text: '<p>Flat search draws a line to <b>every</b> point and measures it. Distance from the question to vacation:</p>' +
          '<div class="formula">√((8.2 − 7.4)² + (2.0 − 2.4)²) = √(0.64 + 0.16) = ' + f(DQ[VAC], 3) + '</div>' +
          '<p>Do that 16 times, sort, keep the 2 smallest. Simple and always right — but the work grows in a straight line with the number of vectors.</p>',
        code: 'D = np.linalg.norm(X - q, axis=1)   # (16,)\ntop2 = np.argsort(D)[:2]             # [0, 1]',
        scene: function (S) {
          return [title('16 vectors → 16 distance calculations'), map({ query: true, rays: ALL }),
            S.box({ key: 'qq', x: 590, y: 150, w: 370, h: 60, text: '16 distances computed', tone: 'orange', size: 17, bold: true, mono: true }),
            side('For 10 million vectors this would be 10 million lines.', 250)];
        }
      },
      {
        chapter: 'Flat search',
        title: 'The exact answer: vacation, then sick leave',
        text: '<p>Sorted by distance, the nearest five are:</p>' +
          '<p>' + RANK.slice(0, 5).map(function (i, r) { return (r + 1) + '. ' + P[i].n + ' <b>' + f(DQ[i], 3) + '</b>'; }).join('<br>') + '</p>' +
          '<p>The true top 2 are <span class="c-green">vacation</span> and <span class="c-green">sick leave</span> — the same as lesson 03. This is the <b>ground truth</b> we will grade the fast indexes against.</p>',
        scene: function (S) {
          var out = [title('Ground truth: the exact 2 nearest'), map({ query: true, good: TRUE2 })];
          for (var r = 0; r < 5; r++) {
            var i = RANK[r];
            out.push(S.box({ key: 'rk' + r, x: 590, y: 120 + r * 62, w: 370, h: 48, text: (r + 1) + '.  ' + P[i].n + '   ' + f(DQ[i], 3), tone: r < 2 ? 'green' : 'muted', mono: true, size: 15, bold: r < 2 }));
          }
          out.push(side('Any index we build should return these two — and recall@2 tells us how often it does.', 450));
          return out;
        }
      },

      /* ============ chapter 4: IVF ============ */
      {
        chapter: 'IVF: search nearby cells',
        title: 'Idea: sort the vectors into neighbourhoods',
        text: '<p>The first index, <span class="term">IVF</span> (inverted file), is the library idea. Ahead of time, split the map into a few <b>cells</b>. At query time, find which cell the question falls in and search only that cell.</p>' +
          '<p>To make the cells we use <span class="term">k-means</span> clustering with <span class="term">nlist</span> = 4. It starts by dropping 4 <span class="c-purple">centroids</span> ✚ on the map — here at (2,2), (2,8), (8,2) and (6,6).</p>',
        deeper: '<p>Real systems start k-means from randomly chosen data points (or the smarter k-means++ seeding). We use fixed starts so the steps are reproducible.</p>',
        scene: function (S) {
          return [title('IVF step 0: place 4 starting centroids'), map({ centroids: KM[0].C, pulseCen: true }),
            side('A centroid ✚ is just a point. Each will become the centre of one cell.', 200)];
        }
      },
      {
        chapter: 'IVF: search nearby cells',
        title: 'k-means: assign every vector to its nearest centroid',
        text: '<p>Each of the 16 vectors joins the <b>nearest</b> centroid. That splits the map into 4 cells — every point in a cell is closer to that cell\'s ✚ than to any other.</p>' +
          '<p>Notice <b>sick leave</b>: it is closest to the (8, 2) centroid, so for now it sits in the time-off cell with vacation.</p>',
        scene: function (S) {
          return [title('Assign: each dot joins its nearest ✚'), map({ centroids: KM[0].C, cells: KM[0].C, assign: KM[0].A }),
            side('Cell sizes: ' + [0, 1, 2, 3].map(function (j) { return KM[0].A.filter(function (a) { return a === j; }).length; }).join(', ') + ' vectors.', 200)];
        }
      },
      {
        chapter: 'IVF: search nearby cells',
        title: 'k-means: move each centroid to the middle',
        text: '<p>Now move each ✚ to the <b>average</b> of the vectors in its cell. The time-off centroid moves to (' + f(KM[1].C[2].x) + ', ' + f(KM[1].C[2].y) + '); the office one moves from (6, 6) to (' + f(KM[1].C[3].x) + ', ' + f(KM[1].C[3].y) + ').</p>' +
          '<p>The cell borders move with them. Then we assign again, and sick leave is now closer to the office centroid — it <b>switches cells</b>.</p>',
        scene: function (S) {
          return [title('Update centroids, re-assign — sick leave switches cell'), map({ centroids: KM[1].C, cells: KM[1].C, assign: KM[1].A, hl: [SICK] }),
            side('Sick leave sits between two clusters, so it ends up in the office cell. k-means only sees distances, not meanings.', 200)];
        }
      },
      {
        chapter: 'IVF: search nearby cells',
        title: 'Converged: 4 cells, 4 inverted lists',
        text: '<p>One more update and nothing changes, so k-means stops (it took ' + (KM.length - 1) + ' updates). Final centroids: ' +
          FIN.C.map(function (c, j) { return CELLNAME[j] + ' (' + f(c.x, 1) + ', ' + f(c.y, 1) + ')'; }).join(', ') + '.</p>' +
          '<p>For each cell the index stores an <span class="term">inverted list</span>: the ids of the vectors inside it. That is all an IVF index is — <b>4 centroids + 4 lists</b>.</p>',
        scene: function (S) {
          var out = [title('The IVF index: centroids + one list per cell'), map({ centroids: FIN.C, cells: FIN.C, assign: FIN.A })];
          for (var j = 0; j < 4; j++) {
            out.push(S.box({ key: 'lst' + j, x: 580, y: 110 + j * 100, w: 380, h: 76, text: names(LISTS[j]), tone: CELLTONE[j], size: 13.5, cls: 'wrap', label: 'list ' + j + ' — ' + CELLNAME[j] + ' (' + LISTS[j].length + ')' }));
          }
          return out;
        }
      },
      {
        chapter: 'IVF: search nearby cells',
        title: 'Query step 1: find the nearest centroid',
        text: '<p>A question arrives. First compare it with the <b>4 centroids</b> only — 4 distance calculations instead of 16:</p>' +
          '<p>' + [0, 1, 2, 3].map(function (j) { return CELLNAME[j] + ' <b>' + f(DC[j], 3) + '</b>'; }).join(' · ') + '</p>' +
          '<p>The nearest is <span class="c-teal">time off</span>, then <span class="c-purple">office</span>. The cells are ranked by these numbers.</p>',
        scene: function (S) {
          var out = [title('Compare the question with 4 centroids'), map({ centroids: FIN.C, cells: FIN.C, assign: FIN.A, query: true })];
          for (var r = 0; r < 4; r++) {
            var j = CORDER[r];
            out.push(S.box({ key: 'cd' + r, x: 590, y: 130 + r * 66, w: 370, h: 50, text: (r + 1) + '. ' + CELLNAME[j] + ' centroid — ' + f(DC[j], 3), tone: r === 0 ? 'orange' : 'muted', size: 15, bold: r === 0, mono: true }));
          }
          out.push(side('Only 4 distances so far.', 410));
          return out;
        }
      },
      {
        chapter: 'IVF: search nearby cells',
        title: 'nprobe = 1: search one cell — and miss',
        text: function () {
          var r = ivf(1);
          return '<p>With <span class="term">nprobe</span> = 1 we scan just the time-off list: ' + names(LISTS[CORDER[0]]) + '. That is ' + LISTS[CORDER[0]].length + ' more distances, ' + r.work + ' in total instead of 16.</p>' +
            '<p>Result: <b>' + names(r.top) + '</b>. Vacation is found — but <span class="c-red">sick leave is missing</span>, because k-means put it in the office cell. Holidays took its place.</p>' +
            '<p>recall@2 = <b>' + f(r.recall, 1) + '</b> — we found 1 of the 2 true neighbours.</p>' +
            '<div class="note warn">The question is close to a cell border. Points just across the border are near the question but live in a cell we did not open. This is the typical way IVF loses recall.</div>';
        }(),
        scene: function (S) {
          var r = ivf(1);
          return [title('nprobe = 1  →  ' + r.work + ' distances, recall@2 = ' + f(r.recall, 1)),
            map({ centroids: FIN.C, cells: FIN.C, assign: FIN.A, strong: r.cells, query: true, good: r.top, hl: [SICK], hlTone: 'red', dimIdx: function (i) { return r.cand.indexOf(i) < 0 && i !== SICK; } }),
            S.box({ key: 'res', x: 590, y: 140, w: 370, h: 60, text: 'returned: ' + names(r.top), tone: 'green', size: 15, bold: true, cls: 'wrap' }),
            S.box({ key: 'miss', x: 590, y: 240, w: 370, h: 60, text: 'missed: sick leave (in the office cell)', tone: 'red', size: 15, bold: true, cls: 'wrap' }),
            side('Searched ' + r.cand.length + ' of 16 vectors.', 340)];
        }
      },
      {
        chapter: 'IVF: search nearby cells',
        title: 'nprobe = 2: open the next cell too',
        text: function () {
          var r = ivf(2);
          return '<p>Raise nprobe to 2: scan the time-off <i>and</i> office lists. ' + r.cand.length + ' vectors, ' + r.work + ' distances in total.</p>' +
            '<p>Result: <b>' + names(r.top) + '</b> — recall@2 = <b>' + f(r.recall, 1) + '</b>. Sick leave is back.</p>' +
            '<p>This is the IVF dial: more cells probed means better recall but more work. In a real index with thousands of cells you might probe 10–50 of them.</p>';
        }(),
        code: 'import faiss\nquant = faiss.IndexFlatL2(d)\nindex = faiss.IndexIVFFlat(quant, d, 4)\nindex.train(X)        # runs k-means\nindex.add(X)          # fills the lists\nindex.nprobe = 2\nD, I = index.search(q, 2)',
        codeTitle: 'IVF in FAISS',
        scene: function (S) {
          var r = ivf(2);
          return [title('nprobe = 2  →  ' + r.work + ' distances, recall@2 = ' + f(r.recall, 1)),
            map({ centroids: FIN.C, cells: FIN.C, assign: FIN.A, strong: r.cells, query: true, good: r.top, dimIdx: function (i) { return r.cand.indexOf(i) < 0; } }),
            S.box({ key: 'res', x: 590, y: 140, w: 370, h: 60, text: 'returned: ' + names(r.top), tone: 'green', size: 15, bold: true, cls: 'wrap' }),
            S.box({ key: 'miss', x: 590, y: 240, w: 370, h: 60, text: 'nothing missed', tone: 'green', size: 15, bold: true, cls: 'wrap' }),
            side('Searched ' + r.cand.length + ' of 16 vectors.', 340)];
        }
      },
      {
        chapter: 'IVF: search nearby cells',
        title: 'Try it: the nprobe dial',
        text: '<p>Drag the slider from 1 to 4 cells. Everything is recomputed: which lists are scanned, how many distances that costs, what comes back, and the recall.</p>' +
          '<p>At nprobe = 4 every cell is opened, so IVF becomes flat search plus the 4 centroid checks — perfect recall, no savings.</p>' +
          '<div class="note scale">Rule of thumb: nlist ≈ √N cells. For 10 million vectors that is a few thousand cells of a few thousand vectors each; probing 20 cells touches well under 1% of the data.</div>',
        scene: function (S, ctx) {
          var np = ctx.state.np == null ? 1 : ctx.state.np;
          var r = ivf(np);
          return [title('IVF: nprobe trades work for recall'),
            map({ centroids: FIN.C, cells: FIN.C, assign: FIN.A, strong: r.cells, query: true, good: r.top, dimIdx: function (i) { return r.cand.indexOf(i) < 0; } }),
            S.html({
              key: 'ui', x: 590, y: 110, w: 370, h: 70,
              html: '<div style="font-size:14px;font-weight:600;margin-bottom:8px">nprobe = <span id="npv">1</span> of 4 cells</div>' +
                '<input id="npslider" type="range" min="1" max="4" step="1" value="1" style="width:100%">'
            }),
            S.box({ key: 'res', x: 590, y: 210, w: 370, h: 56, text: 'returned: ' + names(r.top), tone: 'green', size: 15, bold: true, cls: 'wrap' }),
            S.box({ key: 'wk', x: 590, y: 290, w: 175, h: 70, text: r.work + ' distances', tone: 'orange', size: 16, bold: true, mono: true, label: 'work (flat = 16)' }),
            S.box({ key: 'rc', x: 785, y: 290, w: 175, h: 70, text: 'recall@2 = ' + f(r.recall, 1), tone: r.recall === 1 ? 'green' : 'red', size: 16, bold: true, mono: true, label: 'quality' }),
            side('Scanned lists: ' + r.cells.map(function (c) { return CELLNAME[c]; }).join(', ') + '.', 400)];
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var sl = el.querySelector('#npslider'), out = el.querySelector('#npv');
          if (!sl) return;
          var v = ctx.state.np == null ? 1 : ctx.state.np;
          sl.value = String(v); out.textContent = String(v);
          function onInput() { ctx.state.np = parseInt(sl.value, 10); out.textContent = sl.value; ctx.refresh(); }
          sl.addEventListener('input', onInput);
          return function () { sl.removeEventListener('input', onInput); };
        }
      },

      /* ============ chapter 5: HNSW ============ */
      {
        chapter: 'HNSW: walk a graph',
        title: 'Idea: link every vector to its neighbours',
        text: '<p>The second index, <span class="term">HNSW</span>, uses no cells at all. Instead it builds a <b>graph</b>: every vector is linked to a few of its nearest neighbours.</p>' +
          '<p>Here each of the 16 points is linked to its 3 nearest, giving ' + L0E.length + ' links. Building this takes time, but it is done once, when vectors are inserted.</p>' +
          '<div class="note analogy">Like asking for directions in a city where nobody has a map: each person only knows their immediate neighbours, but "go to whichever neighbour is closer to the station" still gets you there.</div>',
        scene: function (S) {
          return [title('A neighbour graph: each dot linked to its 3 nearest'), map({ edges: L0E }),
            side(L0E.length + ' links. Each link joins two vectors that are close to each other.', 200)];
        }
      },
      {
        chapter: 'HNSW: walk a graph',
        title: 'Greedy search: always step closer',
        text: '<p>To search, start at a fixed <b>entry point</b> — here <span class="c-orange">laptop</span>, far away in the IT corner — and do <span class="term">greedy search</span>:</p>' +
          '<ol><li>Look at the current node\'s neighbours.</li><li>Move to whichever is closest to the question.</li><li>Stop when none is closer than where you are.</li></ol>' +
          '<p>Watch the walk: ' + FLATWALK.path.map(function (i) { return P[i].n; }).join(' → ') + '. ' + (FLATWALK.path.length - 1) + ' hops, ' + FLATWALK.evals + ' distances computed.</p>',
        scene: function (S) {
          return [title('Greedy walk from the entry point'), map({ edges: L0E, query: true, path: FLATWALK.path, hl: FLATWALK.path.slice(0, -1), good: [FLATWALK.path[FLATWALK.path.length - 1]] }),
            S.box({ key: 'hops', x: 590, y: 150, w: 370, h: 60, text: (FLATWALK.path.length - 1) + ' hops, ' + FLATWALK.evals + ' distances', tone: 'orange', size: 17, bold: true, mono: true }),
            side('It reached vacation, the true nearest neighbour. But the walk crawled across the whole map one short link at a time.', 250)];
        }
      },
      {
        chapter: 'HNSW: walk a graph',
        title: 'The problem with one flat graph',
        text: '<p>With only short links, every search has to crawl across the map one small step at a time. On 16 points that is ' + (FLATWALK.path.length - 1) + ' hops; on 10 million points it could be hundreds.</p>' +
          '<p>Road networks solve this with <b>motorways</b>: drive the motorway to the right city, then take local roads. HNSW adds exactly that — sparse upper <b>layers</b> with long links.</p>',
        scene: function (S) {
          return [title('Short links only = many hops'), map({ edges: L0E, query: true, path: FLATWALK.path }),
            S.box({ key: 'hops', x: 590, y: 150, w: 370, h: 100, text: 'Local roads only: fine for a village, slow for a country.', tone: 'red', size: 16, bold: true, cls: 'wrap' }),
            side('Next: add an express layer on top.', 300)];
        }
      },
      {
        chapter: 'HNSW: walk a graph',
        title: 'Add layers: a few nodes with long links',
        text: '<p>HNSW is <i>hierarchical</i>. Every vector lives on <b>layer 0</b> with its short links. A random few are also promoted to <b>layer 1</b>, linked to each other with longer links — and fewer still to <b>layer 2</b>.</p>' +
          '<p>Our index: layer 2 = {' + names(L2N) + '}, layer 1 = {' + names(L1N) + '}, layer 0 = all 16.</p>' +
          '<p>The picture now shows only <b>layer 1</b>: 6 nodes, long links that cross the whole map.</p>',
        deeper: '<p>Each new vector is given a top layer drawn at random from a decaying distribution, so each layer has roughly 1/M as many nodes as the one below. That gives about log(N) layers — the same trick as a skip list.</p>',
        scene: function (S) {
          return [title('Layer 1: the express network'), map({ edges: L1E, edgeTone: 'purple', hl: L1N, hlTone: 'purple', dimIdx: function (i) { return L1N.indexOf(i) < 0; } }),
            S.box({ key: 'lay', x: 590, y: 140, w: 370, h: 150, text: 'layer 2:  ' + L2N.length + ' nodes\nlayer 1:  ' + L1N.length + ' nodes\nlayer 0:  ' + N + ' nodes (all)', tone: 'purple', size: 16, bold: true, mono: true, label: 'the hierarchy' }),
            side('Higher layers = fewer nodes = longer jumps.', 330)];
        }
      },
      {
        chapter: 'HNSW: walk a graph',
        title: 'Search starts on the top layer',
        text: '<p>Search begins at the entry point on the <b>top layer</b>, layer 2. It only holds ' + names(L2N) + '.</p>' +
          '<p>Greedy step: canteen is closer to the question (' + f(DQ[14], 2) + ') than laptop (' + f(DQ[8], 2) + '), so jump to canteen — one hop across most of the map.</p>',
        scene: function (S) {
          return [title('Layer 2: one long jump'), map({ edges: L2E, edgeTone: 'purple', query: true, path: W2.path, hl: L2N, hlTone: 'purple', glowIdx: W2.path[W2.path.length - 1], dimIdx: function (i) { return L2N.indexOf(i) < 0; } }),
            S.box({ key: 'lay', x: 590, y: 140, w: 370, h: 60, text: 'layer 2: ' + W2.path.map(function (i) { return P[i].n; }).join(' → '), tone: 'orange', size: 16, bold: true }),
            side('No neighbour on layer 2 is closer than canteen, so drop down a layer, staying at canteen.', 240)];
        }
      },
      {
        chapter: 'HNSW: walk a graph',
        title: 'Drop to layer 1 and keep going',
        text: '<p>On layer 1, start from canteen and repeat greedy search. Canteen\'s layer-1 neighbours include <span class="c-orange">vacation</span> (' + f(DQ[0], 3) + ' from the question), so step there.</p>' +
          '<p>From vacation no layer-1 neighbour is closer. Drop to layer 0.</p>',
        scene: function (S) {
          return [title('Layer 1: canteen → vacation'), map({ edges: L1E, edgeTone: 'purple', query: true, path: W1.path, hl: L1N, hlTone: 'purple', glowIdx: W1.path[W1.path.length - 1], dimIdx: function (i) { return L1N.indexOf(i) < 0; } }),
            S.box({ key: 'lay', x: 590, y: 140, w: 370, h: 60, text: 'layer 1: ' + W1.path.map(function (i) { return P[i].n; }).join(' → '), tone: 'orange', size: 16, bold: true }),
            side('Two long jumps have already brought us next to the question.', 240)];
        }
      },
      {
        chapter: 'HNSW: walk a graph',
        title: 'Layer 0: finish locally',
        text: '<p>On layer 0 every vector is present with its short links. Vacation\'s neighbours are ' + names(nbrs(L0E, 0)) + '. None is closer than vacation, so the walk ends: <b>vacation is the nearest neighbour</b>.</p>' +
          '<p>For the top 2, HNSW keeps a short candidate list as it goes, so vacation\'s neighbour <span class="c-green">sick leave</span> (' + f(DQ[1], 3) + ') comes back too. recall@2 = 1.0.</p>' +
          '<p>Total path: laptop → canteen → vacation, <b>' + (W2.path.length + W1.path.length + W0.path.length - 3) + ' hops</b> instead of ' + (FLATWALK.path.length - 1) + '.</p>',
        scene: function (S) {
          return [title('Layer 0: vacation is the nearest — done'), map({ edges: L0E, query: true, good: TRUE2, glowIdx: 0 }),
            S.box({ key: 'lay', x: 590, y: 140, w: 370, h: 60, text: 'returned: vacation, sick leave', tone: 'green', size: 16, bold: true }),
            S.box({ key: 'hops', x: 590, y: 230, w: 370, h: 60, text: (W2.path.length + W1.path.length + W0.path.length - 3) + ' hops  (vs ' + (FLATWALK.path.length - 1) + ' on layer 0 alone)', tone: 'orange', size: 15, bold: true, mono: true }),
            side('At 10 million vectors the gap is far larger: roughly log(N) hops instead of a long crawl.', 330)];
        }
      },
      {
        chapter: 'HNSW: walk a graph',
        title: 'The two HNSW dials: M and efSearch',
        text: '<p>Two settings control an HNSW index:</p>' +
          '<ul><li><span class="term">M</span> — links per node (we used 3; real indexes use 16–64). More links = fewer dead ends, better recall, more memory.</li>' +
          '<li><span class="term">efSearch</span> — how many candidates to keep while walking. A pure greedy walk (ef = 1) can get stuck at a node that is closer than its neighbours but not the true nearest; a bigger candidate list explores past such traps.</li></ul>' +
          '<div class="note warn">HNSW is the default in most vector databases (pgvector, Qdrant, Weaviate, Chroma, Elasticsearch) because it gives excellent recall at low latency. Its cost is memory: the whole graph — links included — lives in RAM.</div>',
        code: 'import faiss\nindex = faiss.IndexHNSWFlat(d, 32)  # M=32\nindex.add(X)\nindex.hnsw.efSearch = 64\nD, I = index.search(q, 2)',
        codeTitle: 'HNSW in FAISS',
        scene: function (S) {
          return [title('Tuning HNSW'),
            S.box({ key: 'm', x: 80, y: 130, w: 380, h: 140, text: 'M = links per node\n\n↑ recall   ↑ memory   ↑ build time', tone: 'purple', size: 16, bold: true, cls: 'wrap', label: 'set when building' }),
            S.box({ key: 'ef', x: 540, y: 130, w: 380, h: 140, text: 'efSearch = candidates kept\n\n↑ recall   ↑ latency', tone: 'orange', size: 16, bold: true, cls: 'wrap', label: 'set per query' }),
            S.code({ key: 'pg', x: 80, y: 330, w: 840, h: 150, title: 'the same thing in Postgres with pgvector', lang: 'py', plain: true,
              code: 'CREATE INDEX ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);\nSET hnsw.ef_search = 40;\nSELECT text FROM chunks ORDER BY embedding <=> $1 LIMIT 2;' })
          ];
        }
      },

      /* ============ chapter 6: in practice ============ */
      {
        chapter: 'In practice',
        title: 'Flat vs IVF vs HNSW',
        text: '<p>The three approaches side by side, at the scale of millions of vectors:</p>' +
          '<ul><li><b>Flat</b> — exact, no index to build, slow. Fine up to roughly a hundred thousand vectors.</li>' +
          '<li><b>IVF</b> — cheap to build, small memory overhead, recall depends on nprobe.</li>' +
          '<li><b>HNSW</b> — best speed/recall balance, but the graph costs extra RAM and building is slower.</li></ul>' +
          '<div class="note key">Every ANN index is the same deal: spend time and memory up front so each query looks at a tiny fraction of the data, and accept a small, measurable loss of recall.</div>',
        scene: function (S) {
          var data = [['1.00', 'slow', 'none', 'none'], ['0.9+', 'fast', 'small', 'k-means'], ['0.95+', 'fastest', 'graph', 'slowest']];
          return [title('Choosing an index'),
            S.matrix({ key: 'tbl', x: 500, y: 140, anchor: 'top', data: data, cell: 150, cellH: 54, gap: 6, tone: 'neutral', rowLabels: ['flat', 'IVF', 'HNSW'], rowLabelW: 80, colLabels: ['recall', 'query speed', 'extra memory', 'build cost'], hl: [{ rows: [2], tone: 'green' }] }),
            S.text({ key: 'n', x: 500, y: 450, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 14, text: 'Typical figures with sensible settings. Always measure recall on your own data — lesson 07 shows how.' })
          ];
        }
      },
      {
        chapter: 'In practice',
        title: 'Shrinking vectors: quantization',
        text: '<p>Memory is often the real limit. A 1536-dimension float32 vector is <b>6,144 bytes</b>; 10 million of them is 61 GB before any index.</p>' +
          '<p>Vector databases can store a compressed copy instead. <b>Scalar quantization</b> stores each number in 1 byte instead of 4 (4× smaller). ' +
          '<span class="term">Product quantization</span> splits the vector into, say, 96 pieces and stores each piece as a 1-byte code-book id: 96 bytes per vector, 64× smaller.</p>' +
          '<p>Distances on compressed vectors are slightly off, so systems often re-score the top candidates with the full vectors.</p>',
        scene: function (S) {
          return [title('Bytes per 1536-d vector'),
            S.bars({ key: 'qb', x: 80, y: 120, w: 460, h: 330, values: [6144, 1536, 96], labels: ['float32', 'int8 (SQ)', 'PQ, 96 codes'], max: 6400, tone: 'teal', hl: 2, digits: 0, label: 'bytes per vector' }),
            S.box({ key: 'tot', x: 700, y: 150, w: 260, h: 170, text: '10M vectors:\n\nfloat32  61.4 GB\nint8     15.4 GB\nPQ       0.96 GB', tone: 'purple', size: 15, bold: true, mono: true }),
            side('IVF + PQ ("IVFPQ") is the classic way to fit a billion vectors on one machine.', 360)
          ];
        }
      },
      {
        chapter: 'In practice',
        title: 'Metadata filters',
        text: '<p>Often you want "nearest, <b>but only</b> from the HR handbook" or "only documents updated this year". That is a <b>filter</b> on the metadata stored with each record.</p>' +
          '<p>Here the filter <code>source = "handbook.pdf"</code> removes the four <code>it-policy.md</code> chunks before ranking. The answer for our question is unchanged — vacation and sick leave are both handbook chunks.</p>' +
          '<div class="note warn">Filtering <i>after</i> the ANN search can leave you with fewer than k results (all top hits filtered out). Good vector databases filter <i>during</i> the search instead. Check how yours does it.</div>',
        code: 'res = col.query(\n  query_embeddings=[q_vec],\n  n_results=2,\n  where={"source": "handbook.pdf"})',
        codeTitle: 'Chroma filter',
        scene: function (S) {
          return [title('where source = "handbook.pdf"'),
            map({ query: true, good: TRUE2, assign: P.map(function (p) { return p.src === 'it-policy.md' ? 3 : 2; }), dimIdx: function (i) { return P[i].src !== 'handbook.pdf'; } }),
            S.box({ key: 'f1', x: 590, y: 140, w: 370, h: 56, text: '12 handbook.pdf chunks eligible', tone: 'teal', size: 15, bold: true }),
            S.box({ key: 'f2', x: 590, y: 220, w: 370, h: 56, text: '4 it-policy.md chunks filtered out', tone: 'muted', size: 15, bold: true }),
            S.box({ key: 'f3', x: 590, y: 300, w: 370, h: 56, text: 'returned: vacation, sick leave', tone: 'green', size: 15, bold: true })
          ];
        }
      },
      {
        chapter: 'In practice',
        title: 'Which vector database?',
        text: '<p>They all store vectors with metadata and run an ANN index (usually HNSW). They differ in where they run and how they scale:</p>' +
          '<ul><li><b>Libraries</b> — FAISS, hnswlib: an index inside your program, no server.</li>' +
          '<li><b>Your existing database</b> — Postgres + pgvector, Elasticsearch / OpenSearch: vectors next to the rest of your data.</li>' +
          '<li><b>Dedicated vector databases</b> — Chroma, Qdrant, Weaviate, Milvus, and hosted services like Pinecone.</li></ul>' +
          '<p>For a first RAG system, the one you can run most easily is usually the right one. Up to a few million vectors, they all work.</p>',
        scene: function (S) {
          return [title('Three families of vector store'),
            S.box({ key: 'v1', x: 60, y: 140, w: 270, h: 160, text: 'FAISS\nhnswlib\n\nindex in your process', tone: 'yellow', size: 15, bold: true, label: 'library' }),
            S.box({ key: 'v2', x: 365, y: 140, w: 270, h: 160, text: 'Postgres + pgvector\nElasticsearch\n\nvectors beside your data', tone: 'yellow', size: 15, bold: true, label: 'existing database' }),
            S.box({ key: 'v3', x: 670, y: 140, w: 270, h: 160, text: 'Chroma · Qdrant\nWeaviate · Milvus\nPinecone (hosted)', tone: 'yellow', size: 15, bold: true, label: 'dedicated vector DB' }),
            S.text({ key: 'n', x: 500, y: 360, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 14, text: 'Same idea everywhere: records of id + vector + text + metadata, an ANN index, and a query(vector, k, filter) call.' })
          ];
        }
      },
      {
        chapter: 'In practice',
        title: 'Next: putting retrieval into the prompt',
        text: '<p>We can now store millions of chunk vectors and get the nearest few back in milliseconds — vacation and sick leave for our question.</p>' +
          '<p>The next lesson, <b>Retrieve, Augment, Generate</b>, takes those two chunks, pastes them into a prompt template with the question, and has the LLM write a grounded answer with citations.</p>',
        scene: function (S) {
          return [title('Retrieval done: hand the chunks to the LLM'),
            map({ query: true, good: TRUE2 }),
            S.box({ key: 'f1', x: 590, y: 140, w: 370, h: 56, text: 'vector DB: top-2 in milliseconds', tone: 'green', size: 15, bold: true }),
            S.box({ key: 'f2', x: 590, y: 250, w: 370, h: 56, text: 'prompt = question + 2 chunks', tone: 'orange', size: 15, bold: true }),
            S.box({ key: 'f3', x: 590, y: 360, w: 370, h: 56, text: 'LLM writes the answer', tone: 'purple', size: 15, bold: true }),
            S.arrow({ key: 'n1', from: 'f1', to: 'f2', tone: 'muted' }),
            S.arrow({ key: 'n2', from: 'f2', to: 'f3', tone: 'muted' })
          ];
        }
      }
    ],

    summary: [
      'Flat search scores every vector: exact, but at 10M × 1536 it reads 61 GB per question — too slow.',
      'A vector database stores records (id, vector, text, metadata), supports <b>upsert</b> and <b>query(vector, k, filter)</b>, and builds an <b>ANN index</b>.',
      '<b>IVF</b> clusters vectors into cells with k-means and scans only the nprobe nearest cells. On our map nprobe = 1 missed sick leave (recall@2 = 0.5); nprobe = 2 found it.',
      '<b>HNSW</b> links each vector to its neighbours in layered graphs and walks greedily from the top: laptop → canteen → vacation in 2 hops.',
      '<b>recall@k</b> measures what ANN gives up. Dials like nprobe, M and efSearch trade recall against speed and memory.',
      'Quantization shrinks vectors (PQ: 6 KB → 96 bytes) and metadata filters restrict which records can be returned.'
    ],

    quiz: [
      {
        q: 'Why do vector databases use approximate nearest neighbour search instead of flat search?',
        options: ['Flat search gives wrong answers', 'Flat search must compute a distance to every vector, which is too slow at millions of vectors', 'ANN search is more accurate', 'Flat search only works with cosine similarity'],
        answer: 1,
        why: 'Flat search is exact but its cost grows linearly with the number of vectors. ANN indexes look at a tiny fraction of the data and accept a small loss of recall in exchange.'
      },
      {
        q: 'In our IVF example with nprobe = 1, the index returned vacation and holidays. The true top 2 were vacation and sick leave. What is recall@2?',
        options: ['0.0', '0.5', '1.0', '2.0'],
        answer: 1,
        why: 'One of the two true neighbours (vacation) was returned, so recall@2 = 1/2 = 0.5. Sick leave was missed because k-means had put it in the neighbouring office cell.'
      },
      {
        q: 'An IVF index has poor recall. Which change most directly improves it at query time?',
        options: ['Lower nprobe', 'Raise nprobe so more cells are scanned', 'Use fewer dimensions', 'Delete the centroids'],
        answer: 1,
        why: 'Raising nprobe opens more of the nearest cells, so true neighbours just across a cell border are scanned. The cost is more distance calculations per query.'
      },
      {
        q: 'What are the upper layers of an HNSW index for?',
        options: ['Storing the chunk text', 'Long-range links on a few nodes, so search can jump across the data quickly before refining on layer 0', 'Holding a backup copy of the vectors', 'Storing metadata filters'],
        answer: 1,
        why: 'Upper layers contain fewer nodes with longer links — like motorways. The search crosses the map in a few hops up there, then descends to the dense layer 0 to finish locally.'
      },
      {
        q: 'Why does a vector database store the chunk text and metadata, not just the vector?',
        options: ['The vector is too small to search', 'The LLM needs the text to read, and filters and citations need the metadata', 'To make the index faster', 'Because embeddings are encrypted'],
        answer: 1,
        why: 'Search runs on vectors, but the LLM cannot read numbers — it needs the original text. Metadata (source, page, date) drives filtering and lets the answer cite where it came from.'
      }
    ]
  });
})();
