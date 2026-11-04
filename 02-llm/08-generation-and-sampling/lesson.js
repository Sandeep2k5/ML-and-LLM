/* Lesson 02-llm/08 — Generation & Sampling.
   Follows the shared toy example: "the cat sat on the" -> next token.
   Every probability on the stage is computed below from the shared logits,
   so the text and the pictures cannot drift apart. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ */
  /* the numbers                                                          */
  /* ------------------------------------------------------------------ */
  var VOCAB = ['<eos>', 'the', 'cat', 'sat', 'on', 'mat', 'dog', 'ran'];
  var Z = [-1.0, 0.5, 0.2, -0.3, 0.1, 2.1, 1.2, -0.5];
  var NAT = [0, 1, 2, 3, 4, 5, 6, 7];
  var PROMPT = ['the', 'cat', 'sat', 'on', 'the'];

  function r4(x) { return Math.round(x * 10000) / 10000; }
  function f4(x) { return r4(x).toFixed(4); }
  function pct(x) { return (x * 100).toFixed(1) + '%'; }
  function sum(a) { return a.reduce(function (s, v) { return s + v; }, 0); }
  function softmax(z, T) {
    var e = z.map(function (v) { return Math.exp(v / T); });
    var s = sum(e);
    return e.map(function (v) { return v / s; });
  }
  function sortedIdx(p) { return NAT.slice().sort(function (a, b) { return p[b] - p[a]; }); }
  function cumulative(p, order) {
    var c = 0; return order.map(function (i) { c += p[i]; return c; });
  }
  /* smallest set (in sorted order) whose cumulative probability reaches p */
  function nucleus(p, top) {
    var order = sortedIdx(p), c = 0, keep = [];
    for (var j = 0; j < order.length; j++) { keep.push(order[j]); c += p[order[j]]; if (c >= top) break; }
    return keep;
  }
  function renorm(p, keep) {
    var s = 0; keep.forEach(function (i) { s += p[i]; });
    return p.map(function (v, i) { return keep.indexOf(i) >= 0 ? v / s : 0; });
  }

  var EXP = Z.map(function (v) { return Math.exp(v); });
  var EXPSUM = sum(EXP);
  var P1 = softmax(Z, 1);
  var P05 = softmax(Z, 0.5);
  var P2 = softmax(Z, 2);
  var P01 = softmax(Z, 0.1);
  var ORD = sortedIdx(P1);                       /* mat dog the cat on sat ran <eos> */
  var CUM1 = cumulative(P1, ORD);
  var TOPK = ORD.slice(0, 3);                    /* mat dog the */
  var TOPK_MASS = sum(TOPK.map(function (i) { return P1[i]; }));
  var PK = renorm(P1, TOPK);
  var TOPP = 0.8;
  var NUC1 = nucleus(P1, TOPP);                  /* 4 tokens */
  var NUC1_MASS = sum(NUC1.map(function (i) { return P1[i]; }));
  var PP = renorm(P1, NUC1);
  var NUC05 = nucleus(P05, TOPP);                /* 2 tokens */
  var NUC2 = nucleus(P2, TOPP);                  /* 6 tokens */
  var ORD2 = sortedIdx(P2), ORD05 = sortedIdx(P05);
  var CUM2 = cumulative(P2, ORD2), CUM05 = cumulative(P05, ORD05);
  var TOPK2_MASS = sum(ORD2.slice(0, 3).map(function (i) { return P2[i]; }));
  var TAIL = [0, 3, 7];                          /* tokens below 5% at T = 1 */
  var TAIL_MASS = sum(TAIL.map(function (i) { return P1[i]; }));

  /* the final distribution we sample from: top-p (0.8) at T = 1 */
  var DRAW_ORDER = NUC1.slice();
  var DRAW_P = DRAW_ORDER.map(function (i) { return PP[i]; });
  var DRAW_CUM = (function () { var c = 0; return DRAW_P.map(function (v) { c += v; return c; }); })();
  function pickFor(u) { for (var j = 0; j < DRAW_CUM.length; j++) if (u < DRAW_CUM[j]) return j; return DRAW_CUM.length - 1; }
  var U1 = 0.62, U2 = 0.31;
  var PICK1 = DRAW_ORDER[pickFor(U1)];           /* dog */
  var PICK2 = DRAW_ORDER[pickFor(U2)];           /* mat */

  /* ------------------------------------------------------------------ */
  /* drawing helpers                                                      */
  /* ------------------------------------------------------------------ */
  var S = LV.S;

  function title(t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }
  function note(t, y, w) {
    return S.text({ key: 'note', x: 500, y: y || 500, anchor: 'top', w: w || 800, cls: 'wrap center neutraltext', size: 14, text: t });
  }

  /* A bar chart whose bars are keyed by TOKEN, not by position, so sorting
     the order makes the bars slide sideways instead of changing height. */
  var CH = { x: 80, y: 150, w: 840, h: 280 };
  function dist(o) {
    var g = { x: o.x == null ? CH.x : o.x, y: o.y == null ? CH.y : o.y, w: o.w || CH.w, h: o.h || CH.h };
    var order = o.order || NAT, probs = o.probs, n = order.length;
    var slot = g.w / n, bw = Math.min(64, slot * 0.6);
    var base = g.y + g.h, max = o.max || 0.7, room = g.h - 22;
    var hl = o.hl || [], keep = o.keep || null, digits = o.digits == null ? 4 : o.digits;
    var out = [];
    out.push(S.box({ key: 'd.ax', x: g.x, y: base, w: g.w, h: 2, text: '', style: { padding: '0', 'border-width': '1px' }, tone: 'muted', allowOverlap: true }));
    if (o.label) out.push(S.text({ key: 'd.title', x: g.x, y: g.y - 6, anchor: 'bl', text: o.label, size: 14, bold: true, tone: o.tone || 'green' }));
    order.forEach(function (i, j) {
      var cx = g.x + slot * j + slot / 2;
      var removed = keep && keep.indexOf(i) < 0;
      var tone = removed ? 'red' : (hl.indexOf(i) >= 0 ? 'orange' : (o.tone || 'green'));
      var v = probs[i];
      var bh = Math.max(2, Math.min(1, v / max) * room);
      out.push(S.box({ key: 'd.b' + i, x: cx, y: base, anchor: 'bottom', w: bw, h: bh, text: '', cls: 'lv-bar', style: { padding: '0' }, tone: tone, dim: removed || (o.dimAll ? true : undefined), glow: o.glow === i || undefined, tip: VOCAB[i] + ': ' + f4(v) }));
      out.push(S.text({ key: 'd.v' + i, x: cx, y: base - bh - 4, anchor: 'bottom', text: v.toFixed(digits), size: 12.5, mono: true, tone: tone, bold: hl.indexOf(i) >= 0, dim: removed || o.dimAll || undefined }));
      out.push(S.text({ key: 'd.l' + i, x: cx, y: base + 6, anchor: 'top', text: VOCAB[i], size: 14, mono: true, tone: hl.indexOf(i) >= 0 ? 'orange' : (removed ? 'red' : 'neutral'), bold: hl.indexOf(i) >= 0, dim: removed || o.dimAll || undefined }));
      if (o.cum) out.push(S.text({ key: 'd.c' + i, x: cx, y: base + 28, anchor: 'top', text: o.cum[j].toFixed(4), size: 12.5, mono: true, tone: removed ? 'red' : 'teal', dim: removed || undefined }));
    });
    if (o.cut != null) {
      var xc = g.x + slot * o.cut;
      out.push(S.arrow({ key: 'cut', points: [[xc, g.y - 4], [xc, base + (o.cum ? 50 : 26)]], head: false, dashed: true, tone: 'red', width: 2 }));
      out.push(S.text({ key: 'cut.t', x: xc + 8, y: g.y - 2, anchor: 'tl', text: o.cutLabel, size: 13, bold: true, tone: 'red' }));
    }
    return out;
  }

  /* the logit vector, used in several chapters */
  function zvec(o) {
    return S.vector({
      key: o.key || 'z', x: 500, y: o.y, anchor: 'top', values: o.values || Z, cell: 64, cellH: 38, digits: o.digits == null ? 1 : o.digits,
      tone: o.tone || 'accent', label: o.label || 'logits z', labels: o.noLabels ? null : VOCAB, showShape: o.shape === false ? false : '1 × 8',
      hl: o.hl, focus: o.focus, dim: o.dim
    });
  }

  /* the prompt as a row of tokens */
  function promptRow(y, x0, dx, extra) {
    var out = PROMPT.map(function (t, i) {
      return S.token({ key: 'tk' + i, x: x0 + i * dx, y: y, anchor: 'center', text: t, tone: 'accent', size: 15 });
    });
    return out.concat(extra || []);
  }

  var TSTEPS = {};
  function tempScene(T, ttl, extraNote) {
    var p = softmax(Z, T);
    var top = p.indexOf(Math.max.apply(null, p));
    return [
      title(ttl),
      zvec({ y: 62, shape: false }),
      S.arrow({ key: 'a.zt', points: [[500, 144], [500, 178]], tone: 'orange', label: '÷ T   (T = ' + T + ')', labelDx: 70 }),
      zvec({ key: 'zt', y: 180, values: Z.map(function (v) { return r4(v / T); }), digits: 2, tone: 'orange', label: 'z / T', noLabels: true, shape: false })
    ].concat(tempTail(p, top))
      .concat(extraNote ? [note(extraNote, 536)] : []);
  }
  function tempTail(p, top) {
    return [S.arrow({ key: 'a.sm', points: [[500, 244], [500, 296]], tone: 'muted', label: 'softmax', labelDx: 44 })]
      .concat(dist({ probs: p, y: 322, h: 168, hl: [top], max: 1, label: 'p = softmax(z / T)' }));
  }

  LV.create({
    glossary: {
      'autoregressive': 'Generating one token at a time, where every new token is fed back in as input for predicting the next one.',
      'logit': 'A raw, unnormalised score the model gives one vocabulary token. Can be any real number; higher means more likely.',
      'LM head': 'The final linear layer (the "unembedding"). It maps the last hidden vector (d_model numbers) to one logit per vocabulary token.',
      'vocabulary': 'The fixed list of tokens a model knows. Our toy has 8; real models have 32k–200k.',
      'softmax': 'exp each number, then divide by the total. Turns any list of numbers into positive numbers that sum to 1.',
      'probability distribution': 'A list of non-negative numbers that add up to 1 — one probability per possible outcome.',
      'decoding strategy': 'The rule that turns the model\'s probability distribution into one chosen token: greedy, sampling, top-k, top-p, beam search…',
      'greedy decoding': 'Always pick the single most probable token (the argmax). Deterministic.',
      'argmax': 'The position of the largest value in a list. argmax([0.1, 0.7, 0.2]) = 1.',
      'temperature': 'A number T that divides the logits before softmax. T < 1 sharpens the distribution, T > 1 flattens it.',
      'sampling': 'Choosing the next token at random, with each token\'s chance equal to its probability.',
      'top-k': 'Keep only the k most probable tokens, set the rest to zero, renormalise, then sample.',
      'top-p': 'Also called nucleus sampling. Keep the smallest set of top tokens whose probabilities add up to at least p, then renormalise and sample.',
      'renormalise': 'Divide the surviving probabilities by their sum so they add up to 1 again.',
      'long tail': 'The huge number of individually unlikely tokens. Each is tiny, but together they can hold a lot of probability.',
      'seed': 'The starting value of a random-number generator. Same seed, same "random" draws, same output.',
      'eos': 'End-of-sequence token. When the model produces it, generation stops. In our vocab it is id 0, <eos>.',
      'beam search': 'Keep the B best partial sequences at every step instead of one, and return the highest-scoring complete sequence.',
      'stop sequence': 'A string such as "\\n\\nUser:" that ends generation as soon as it appears in the output.'
    },

    steps: [
      /* ============ chapter 1: from vector to logits ============ */
      {
        chapter: 'Vector to logits',
        title: 'An LLM writes one token at a time',
        text: '<p>On the stage is our running prompt, <span class="c-accent">"the cat sat on the"</span>, five tokens going into the <span class="c-purple">model</span>. What comes out is <b>one</b> next token — the <span class="c-green">?</span>.</p>' +
          '<p>That token is then stuck onto the end of the prompt and the whole thing goes round again. This loop is called <span class="term">autoregressive</span> generation: every word of a chatbot\'s reply is produced this way, one token per trip.</p>' +
          '<p>Lessons 2–7 built everything inside the purple box. This lesson is about the very last part: how the model\'s numbers become one <i>chosen</i> token.</p>',
        scene: function () {
          return [
            title('One trip through the model = one new token'),
            S.region({ key: 'prm', x: 50, y: 240, w: 360, h: 110, title: 'prompt · 5 tokens', tone: 'accent' })
          ].concat(promptRow(298, 95, 66)).concat([
            S.box({ key: 'llm', x: 560, y: 295, anchor: 'center', w: 180, h: 90, text: 'LLM\n(transformer)', tone: 'purple', bold: true, size: 16 }),
            S.token({ key: 'nxt', x: 830, y: 295, anchor: 'center', text: ' ? ', tone: 'green', size: 18, glow: true, label: 'next token' }),
            S.arrow({ key: 'a.in', from: 'prm', to: 'llm', tone: 'accent', flow: true }),
            S.arrow({ key: 'a.out', from: 'llm', to: 'nxt', tone: 'green', flow: true }),
            S.arrow({ key: 'a.loop', points: ['nxt@bottom', [830, 440], [230, 440], 'prm@bottom'], dashed: true, tone: 'orange', label: 'append it to the prompt, run again', labelDy: 14 }),
            note('Generating a 100-token answer means running this loop 100 times.', 500)
          ]);
        }
      },
      {
        chapter: 'Vector to logits',
        title: 'Only the last position predicts',
        text: '<p>Open the loop up. The transformer turns each of the 5 input tokens into a vector — <code>h₀ … h₄</code>, each of length <code>d_model = 4</code> in our toy.</p>' +
          '<p>Because of the causal mask from lesson 6, <span class="c-orange">h₄</span> is the only vector that has seen the <i>whole</i> prompt. So it is the one used to predict token number 6. The other four are dimmed: during generation they are not used for prediction at all.</p>' +
          '<div class="note">During <b>training</b> every position predicts its own next token at once (lesson 10). During <b>generation</b> only the last one matters.</div>',
        scene: function () {
          var xs = [180, 330, 480, 630, 780];
          var out = [title('Five vectors come out — only h₄ is used')];
          PROMPT.forEach(function (t, i) {
            out.push(S.token({ key: 'tk' + i, x: xs[i], y: 500, anchor: 'center', text: t, tone: 'accent', size: 15 }));
            out.push(S.arrow({ key: 'up' + i, points: ['tk' + i + '@top', [xs[i], 393]], tone: 'muted' }));
            out.push(S.box({ key: 'h' + i, x: xs[i], y: 180, anchor: 'center', w: 84, h: 50, text: 'h' + '₀₁₂₃₄'[i] + '\n1 × 4', mono: true, size: 13, tone: i === 4 ? 'orange' : 'purple', dim: i < 4, glow: i === 4 }));
            out.push(S.arrow({ key: 'dn' + i, points: [[xs[i], 297], 'h' + i + '@bottom'], tone: i === 4 ? 'orange' : 'muted', dim: i < 4 }));
          });
          out.push(S.box({ key: 'llm', x: 480, y: 345, anchor: 'center', w: 760, h: 90, text: 'transformer blocks × N   (lesson 7)', tone: 'purple', bold: true, size: 16 }));
          out.push(S.token({ key: 'nxt', x: 920, y: 180, anchor: 'center', text: ' ? ', tone: 'green', size: 18, glow: true, label: 'next token' }));
          out.push(S.arrow({ key: 'a.out', from: 'h4@right', to: 'nxt@left', tone: 'green', flow: true }));
          return out;
        }
      },
      {
        chapter: 'Vector to logits',
        title: 'The LM head: 4 numbers in, 8 scores out',
        text: '<p><span class="c-orange">h₄</span> is a vector of 4 numbers. To choose between 8 vocabulary tokens we need 8 numbers — one score per token.</p>' +
          '<p>The <span class="term">LM head</span> is one more matrix, <span class="c-purple">W_U</span>, with shape 4 × 8. It is a plain matrix multiply from lesson 1–2:</p>' +
          '<div class="formula">h₄ (1 × 4) · W_U (4 × 8) → z (1 × 8)</div>' +
          '<p>Each of the 8 outputs is the <b>dot product</b> of h₄ with one column of W_U, so a token scores high when its column points the same way as h₄.</p>' +
          '<div class="note scale">Real models: d_model ≈ 4096 and a <span class="term">vocabulary</span> of 32k–200k tokens, so W_U is about 4096 × 128k — over 500 million weights in this one layer. Many models reuse the embedding matrix from lesson 3 here, transposed ("tied embeddings").</div>',
        code: 'h_last = hidden[:, -1, :]  # (1, 4)\nlogits = h_last @ W_U       # (1,4)@(4,8) -> (1,8)\n\n# Hugging Face does it for you:\nlogits = model(ids).logits[:, -1, :]',
        codeTitle: 'the LM head in PyTorch',
        scene: function () {
          return [
            title('h₄ · W_U = 8 logits, one per vocabulary token'),
            S.box({ key: 'h4', x: 250, y: 170, anchor: 'center', w: 120, h: 60, text: 'h₄\n1 × 4', mono: true, size: 15, tone: 'orange', bold: true, glow: true }),
            S.box({ key: 'head', x: 560, y: 170, anchor: 'center', w: 220, h: 84, text: 'LM head  W_U\n4 × 8', tone: 'purple', bold: true, size: 16, sub: 'learned weights' }),
            S.arrow({ key: 'a.h', from: 'h4@right', to: 'head@left', tone: 'orange', flow: true }),
            S.arrow({ key: 'a.z', points: [[560, 238], [560, 300]], tone: 'purple', flow: true }),
            zvec({ y: 320 }),
            note('Out comes a vector z of shape 1 × 8 — a raw score for every token in the vocabulary.', 470)
          ];
        }
      },
      {
        chapter: 'Vector to logits',
        title: 'Logits are scores, not probabilities',
        text: '<p>These 8 numbers are the <span class="term">logits</span>, z. Read them as "how much the model likes each token": <span class="c-orange">mat = 2.1</span> is the highest, <code>dog = 1.2</code> second, <code>&lt;eos&gt; = −1.0</code> lowest.</p>' +
          '<p>But they are not probabilities yet. Some are negative, and they add up to <code>' + sum(Z).toFixed(1) + '</code>, not 1. You cannot roll a die with them.</p>' +
          '<div class="note warn">A logit of 2.1 does not mean "2.1 times as likely". Logits only make sense relative to each other — add 10 to all eight and the final probabilities do not change at all.</div>',
        scene: function () {
          return [
            title('8 raw scores — the highest is "mat"'),
            S.box({ key: 'h4', x: 250, y: 170, anchor: 'center', w: 120, h: 60, text: 'h₄\n1 × 4', mono: true, size: 15, tone: 'orange', bold: true, dim: true }),
            S.box({ key: 'head', x: 560, y: 170, anchor: 'center', w: 220, h: 84, text: 'LM head  W_U\n4 × 8', tone: 'purple', bold: true, size: 16, sub: 'learned weights', dim: true }),
            S.arrow({ key: 'a.h', from: 'h4@right', to: 'head@left', tone: 'muted' }),
            S.arrow({ key: 'a.z', points: [[560, 238], [560, 300]], tone: 'muted' }),
            zvec({ y: 320, hl: { cells: [[0, 5]], tone: 'orange' } }),
            S.text({ key: 'zsum', x: 500, y: 450, anchor: 'top', text: 'sum = −1.0 + 0.5 + 0.2 − 0.3 + 0.1 + 2.1 + 1.2 − 0.5 = ' + sum(Z).toFixed(1) + '   (not 1)', size: 14, mono: true, tone: 'red' }),
            note('Negative numbers and a total that is not 1: these are not probabilities yet.', 500)
          ];
        }
      },

      /* ============ chapter 2: logits to probabilities ============ */
      {
        chapter: 'Softmax',
        title: 'Step 1 of softmax: exponentiate',
        text: '<p>The fix is <span class="term">softmax</span>, from lesson 4. First, take <code>e^z</code> of every logit. The <span class="c-orange">orange row</span> is new: <code>e^2.1 = ' + f4(EXP[5]) + '</code>, <code>e^1.2 = ' + f4(EXP[6]) + '</code>, <code>e^−1.0 = ' + f4(EXP[0]) + '</code>.</p>' +
          '<p>Why exp? Two reasons. It turns <b>every</b> number positive, even −1.0. And it keeps the order: a bigger logit always gives a bigger exp. It also stretches the gaps — a 0.9 lead in logits (2.1 vs 1.2) becomes a 2.5× lead in exp (8.17 vs 3.32).</p>',
        deeper: '<p>Exp is also what makes "add 10 to every logit" harmless: <code>e^(z+10) = e^z · e^10</code>, and the e^10 cancels when we divide by the total in the next step. Real code exploits this by subtracting the max logit first, so exp never overflows.</p>',
        scene: function () {
          return [
            title('e^z: every score becomes positive'),
            zvec({ y: 90 }),
            S.arrow({ key: 'a.exp', from: 'z@bottom', to: 'ez@top', tone: 'orange', label: 'e^z  for each of the 8', labelDx: 92 }),
            zvec({ key: 'ez', y: 220, values: EXP.map(r4), digits: 4, tone: 'orange', label: 'e^z', noLabels: true }),
            note('All eight are positive now, and "mat" is still the largest. But they sum to ' + f4(EXPSUM) + ', not 1.', 360)
          ];
        }
      },
      {
        chapter: 'Softmax',
        title: 'Step 2 of softmax: divide by the total',
        text: '<p>Add the 8 exps: <code>' + EXP.map(function (v) { return v.toFixed(2); }).join(' + ') + ' = ' + f4(EXPSUM) + '</code>.</p>' +
          '<p>Divide each one by that total. <code>8.1662 / 17.1768 = ' + f4(P1[5]) + '</code> for <span class="c-green">mat</span>, <code>3.3201 / 17.1768 = ' + f4(P1[6]) + '</code> for dog, and so on.</p>' +
          '<p>The <span class="c-green">green row</span> is now a real <span class="term">probability distribution</span>: 8 non-negative numbers that add up to exactly 1.</p>',
        code: 'import numpy as np\nz = np.array([-1.0, 0.5, 0.2, -0.3,\n               0.1, 2.1, 1.2, -0.5])\ne = np.exp(z - z.max())  # max-shift: no overflow\np = e / e.sum()\np.round(4)[5]            # 0.4754 ("mat")',
        codeTitle: 'softmax in numpy',
        scene: function () {
          return [
            title('Divide by ' + f4(EXPSUM) + ' → probabilities'),
            zvec({ y: 90, dim: true }),
            S.arrow({ key: 'a.exp', from: 'z@bottom', to: 'ez@top', tone: 'muted', label: 'e^z  for each of the 8', labelDx: 92 }),
            zvec({ key: 'ez', y: 220, values: EXP.map(r4), digits: 4, tone: 'purple', label: 'e^z', noLabels: true }),
            S.arrow({ key: 'a.div', from: 'ez@bottom', to: 'p@top', tone: 'green', label: '÷ ' + f4(EXPSUM) + '  (the sum)', labelDx: 98 }),
            zvec({ key: 'p', y: 345, values: P1.map(r4), digits: 4, tone: 'green', label: 'p = softmax(z)', noLabels: true, hl: { cells: [[0, 5]], tone: 'green' } }),
            S.text({ key: 'psum', x: 500, y: 460, anchor: 'top', text: 'sum of p = ' + sum(P1).toFixed(4), size: 15, mono: true, bold: true, tone: 'green' })
          ];
        }
      },
      {
        chapter: 'Softmax',
        title: 'The model\'s whole answer is a distribution',
        text: '<p>Same 8 probabilities, drawn as bars so you can see their shape. <span class="c-green">mat</span> gets ' + pct(P1[5]) + ', <code>dog</code> ' + pct(P1[6]) + ', and the rest share what is left.</p>' +
          '<p>This is the point most people miss: <b>the model does not output a word</b>. It outputs this distribution. Turning it into one word is a separate choice called the <span class="term">decoding strategy</span>, and that choice is what the rest of this lesson is about.</p>' +
          '<div class="note key">Same model, same distribution, different decoding strategy → different text. Temperature, top-k and top-p are all decoding settings; none of them changes a single weight.</div>',
        scene: function () {
          return [title('The model\'s output: one probability per token')]
            .concat(dist({ probs: P1, hl: [5], label: 'p = softmax(z)   ·   8 bars, total height 1' }))
            .concat([note('Next question: which ONE token do we actually write?', 500)]);
        }
      },

      /* ============ chapter 3: greedy ============ */
      {
        chapter: 'Greedy',
        title: 'Greedy decoding: take the tallest bar',
        text: '<p>The simplest strategy is <span class="term">greedy decoding</span>: pick the <span class="term">argmax</span>, the single most probable token, every time.</p>' +
          '<p>Here that is token 5, <span class="c-orange">mat</span>, at ' + pct(P1[5]) + '. No randomness involved.</p>' +
          '<div class="note">Notice you do not even need softmax for this: the biggest logit always becomes the biggest probability, so <code>argmax(z)</code> gives the same answer as <code>argmax(p)</code>.</div>',
        code: 'next_id = int(np.argmax(p))   # 5\nnext_tok = vocab[next_id]     # "mat"',
        scene: function () {
          return [
            title('Greedy: argmax(p) = 5 → "mat"', 'orange'),
            S.box({ key: 'rule', x: 760, y: 75, anchor: 'center', w: 260, h: 44, text: 'argmax(p) = 5  →  "mat"', mono: true, bold: true, tone: 'orange' })
          ].concat(dist({ probs: P1, hl: [5], glow: 5, label: 'p = softmax(z)' }))
            .concat([note('Every other bar is ignored, however tall it is.', 500)]);
        }
      },
      {
        chapter: 'Greedy',
        title: 'Append the token and go round again',
        text: '<p>The chosen token <span class="c-green">mat</span> flies out of the chart and is appended to the prompt. Now the sequence is 6 tokens long: <code>the cat sat on the mat</code>.</p>' +
          '<p>The model runs again on all 6, produces a brand-new set of 8 logits for position 7, we pick again, append again… until a stop condition (end of this lesson).</p>' +
          '<div class="note analogy">It is like typing with phone autocomplete and always tapping the middle suggestion. Each tap changes what the phone suggests next.</div>',
        scene: function () {
          return [
            title('Append "mat" → 6 tokens → run the model again')
          ].concat(dist({ probs: P1, hl: [5], label: 'p = softmax(z)', y: 110, h: 250 }))
            .concat(promptRow(470, 200, 76, [
              S.token({ key: 'tk5', x: 200 + 5 * 76, y: 470, anchor: 'center', text: 'mat', tone: 'green', size: 15, glow: true, from: 'd.b5' }),
              S.region({ key: 'seq', x: 150, y: 430, w: 500, h: 80, title: 'sequence · now 6 tokens', tone: 'accent' }),
              S.box({ key: 'again', x: 830, y: 470, anchor: 'center', w: 190, h: 64, text: 'run the model\non 6 tokens', tone: 'purple', size: 14 }),
              S.arrow({ key: 'a.again', from: 'seq', to: 'again', tone: 'orange', flow: true, label: 'loop' })
            ]));
        }
      },
      {
        chapter: 'Greedy',
        title: 'Greedy is deterministic — and that has a cost',
        text: '<p>Greedy has one great property: the same prompt <b>always</b> gives the same output. That is ideal for extraction, classification, code and tests.</p>' +
          '<p>Its weakness is the <span class="c-red">red box</span>. Greedy text tends to be bland, and it easily falls into a loop: once "the cat sat on the mat." becomes the most likely continuation of itself, greedy repeats it forever, because nothing ever pushes it off the top choice.</p>' +
          '<div class="note warn">Greedy picks the best token at <i>each step</i>, not the best <i>sentence</i>. A slightly less likely word now can lead to a far more likely sentence overall — greedy can never find it.</div>',
        deeper: '<p><span class="term">Beam search</span> attacks the "best sentence" problem: it keeps the B highest-scoring partial sequences (say B = 4) at every step and returns the best finished one. It is still common in translation and speech recognition, but for open-ended chat it makes text even more repetitive, so chat models use sampling instead.</p>',
        scene: function () {
          return [
            title('Same prompt → same output, every time'),
            S.box({ key: 'good', x: 260, y: 200, anchor: 'center', w: 380, h: 120, tone: 'green', size: 15, text: 'good for\nextraction · classification · code · maths\nreproducible tests' }),
            S.box({ key: 'bad', x: 740, y: 200, anchor: 'center', w: 380, h: 120, tone: 'red', size: 15, text: 'bad for\nstories · brainstorming · chat\nbland, repetitive text' }),
            S.box({ key: 'loop', x: 500, y: 390, anchor: 'center', w: 860, h: 70, tone: 'red', mono: true, size: 15, text: 'the cat sat on the mat. the cat sat on the mat. the cat sat on the mat. the cat …', label: 'a typical greedy failure: a repetition loop' })
          ];
        }
      },
      {
        chapter: 'Greedy',
        title: 'The model said more than "mat"',
        text: '<p>Look at the distribution again. "mat" got ' + pct(P1[5]) + ' — which means the model put <b>' + pct(1 - P1[5]) + '</b> of its belief on <span class="c-accent">something else</span>: dog, the, cat…</p>' +
          '<p>Greedy throws all of that away. <span class="term">Sampling</span> respects it: choose at random, with each token\'s chance equal to its bar. Roll the dice 1000 times and "mat" comes out about 475 times, "dog" about 193.</p>' +
          '<p>That is why your chatbot gives a different answer when you hit "regenerate". The rest of the lesson is about controlling that randomness.</p>',
        scene: function () {
          var others = NAT.filter(function (i) { return i !== 5; });
          return [
            title(pct(1 - P1[5]) + ' of the probability is NOT on "mat"'),
            S.box({ key: 'rule', x: 760, y: 75, anchor: 'center', w: 300, h: 44, text: 'mat ' + pct(P1[5]) + '   ·   others ' + pct(1 - P1[5]), mono: true, bold: true, tone: 'accent' })
          ].concat(dist({ probs: P1, hl: [5], tone: 'accent', label: 'p = softmax(z)' }))
            .concat([note('Greedy picks mat 100% of the time. Sampling picks it ' + pct(P1[5]) + ' of the time — exactly what the model believes.', 500)])
            .concat(others.length ? [] : []);
        }
      },

      /* ============ chapter 4: temperature ============ */
      {
        chapter: 'Temperature',
        title: 'Temperature divides the logits',
        text: '<p><span class="term">Temperature</span> T is one number applied <i>before</i> softmax: divide every logit by T.</p>' +
          '<div class="formula">p = softmax(z / T)</div>' +
          '<p>The stage now has three layers: the <span class="c-accent">logits</span>, the <span class="c-orange">logits ÷ T</span>, and the resulting <span class="c-green">probabilities</span>. With <b>T = 1</b> nothing changes: z / 1 = z, and the bars are exactly the ones you have already seen.</p>',
        code: 'def softmax_T(z, T):\n    z = z / T\n    e = np.exp(z - z.max())\n    return e / e.sum()',
        scene: function () { return tempScene(1, 'T = 1: the model\'s own distribution'); }
      },
      {
        chapter: 'Temperature',
        title: 'Low temperature sharpens',
        text: '<p>Set <b>T = 0.5</b>. Dividing by 0.5 <i>doubles</i> every logit: 2.1 → 4.2, 1.2 → 2.4. The gap between mat and dog grows from 0.9 to 1.8.</p>' +
          '<p>Exp turns that bigger gap into a much bigger ratio, so the bars change shape: <span class="c-orange">mat</span> rises from ' + pct(P1[5]) + ' to <b>' + pct(P05[5]) + '</b>, dog falls to ' + pct(P05[6]) + ', and the small tokens almost vanish (<code>&lt;eos&gt;</code> is now ' + f4(P05[0]) + ').</p>' +
          '<p>Low temperature = more confident, more predictable, closer to greedy.</p>',
        scene: function () { return tempScene(0.5, 'T = 0.5: mat jumps to ' + pct(P05[5])); }
      },
      {
        chapter: 'Temperature',
        title: 'High temperature flattens',
        text: '<p>Set <b>T = 2</b>. Dividing by 2 <i>halves</i> every logit: 2.1 → 1.05, 1.2 → 0.6. The gaps shrink, so the bars move toward equal height.</p>' +
          '<p><span class="c-orange">mat</span> falls to <b>' + pct(P2[5]) + '</b>; unlikely tokens like <code>&lt;eos&gt;</code> climb to ' + pct(P2[0]) + '. Sample from this and you get more surprising choices — sometimes creative, sometimes nonsense.</p>' +
          '<div class="note warn">Temperature never changes the <b>ranking</b>. Look at the bars at T = 0.5, 1 and 2: mat is first, dog second, every time. Temperature only changes how far ahead the leader is. It does not make the model know more.</div>',
        scene: function () { return tempScene(2, 'T = 2: mat falls to ' + pct(P2[5])); }
      },
      {
        chapter: 'Temperature',
        title: 'T → 0 becomes greedy',
        text: '<p>Push T down to <b>0.1</b>: logits are multiplied by 10, so mat (21) is 9 points ahead of dog (12). After exp that is a factor of e^9 ≈ 8100, and mat gets <b>' + pct(P01[5]) + '</b>.</p>' +
          '<p>In the limit T → 0 all probability lands on the argmax — sampling turns into greedy decoding. That is why "temperature 0" in an API means "deterministic, always the top token".</p>' +
          '<div class="note">T = 0 itself would divide by zero, so libraries special-case it: they skip softmax and just take the argmax.</div>',
        scene: function () { return tempScene(0.1, 'T = 0.1: practically greedy'); }
      },
      {
        chapter: 'Temperature',
        title: 'Try it: drag the temperature',
        text: '<p>Drag the slider. Every position recomputes <code>z / T</code> and the softmax for real.</p>' +
          '<ul><li>Below 1: the leader runs away with it.</li><li>At 1: the model\'s raw beliefs.</li><li>Above 1: flatter, more random.</li></ul>' +
          '<p>Watch the order of the bars: it never changes, whatever T you choose.</p>' +
          '<div class="note scale">Typical API defaults are around T = 0.7–1.0 for chat. T = 0 for extraction or code. Most APIs cap T at 2, because beyond that text quickly becomes gibberish.</div>',
        scene: function (S2, ctx) {
          var T = ctx.state.T == null ? 1 : ctx.state.T;
          var p = softmax(Z, T);
          var top = p.indexOf(Math.max.apply(null, p));
          return [
            title('softmax(z / T) — drag T'),
            S.html({
              key: 'ui', x: 500, y: 66, anchor: 'top', w: 420, h: 76,
              html: '<div style="font-size:14px;font-weight:600;margin-bottom:6px">temperature T = <span id="tv">1.00</span></div>' +
                '<input id="tslider" type="range" min="0.1" max="3" step="0.05" value="1" style="width:100%">' +
                '<div style="font-size:12px;color:var(--muted);margin-top:3px">0.1 = nearly greedy · 1 = model as trained · 3 = nearly uniform</div>'
            }),
            zvec({ key: 'zt', y: 180, values: Z.map(function (v) { return r4(v / T); }), digits: 2, tone: 'orange', label: 'z / T', noLabels: true, shape: false })
          ].concat(tempTail(p, top));
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var slider = el.querySelector('#tslider'), out = el.querySelector('#tv');
          if (!slider) return;
          var T = ctx.state.T == null ? 1 : ctx.state.T;
          slider.value = String(T);
          out.textContent = T.toFixed(2);
          function onInput() {
            ctx.state.T = parseFloat(slider.value);
            out.textContent = ctx.state.T.toFixed(2);
            ctx.refresh();
          }
          slider.addEventListener('input', onInput);
          return function () { slider.removeEventListener('input', onInput); };
        }
      },

      /* ============ chapter 5: top-k and top-p ============ */
      {
        chapter: 'Top-k & top-p',
        title: 'The long tail',
        text: '<p>Back at T = 1. The three <span class="c-red">red</span> bars — <code>&lt;eos&gt;</code>, <code>sat</code>, <code>ran</code> — are each under 5%. "the cat sat on the sat" is not English, yet plain sampling picks one of these ' + pct(TAIL_MASS) + ' of the time.</p>' +
          '<p>This is the <span class="term">long tail</span>. In our toy it is 3 tokens. In a real model it is ~100 000 tokens, each with a probability like 0.00001 — individually nothing, but together they can hold 10–30% of the probability. One bad draw from the tail and the sentence goes off the rails, and every later token builds on the mistake.</p>' +
          '<p>Temperature cannot fix this without also squashing the good alternatives. So we cut the tail off directly.</p>',
        scene: function () {
          return [title('Unlikely tokens add up: ' + pct(TAIL_MASS) + ' in the red tail')]
            .concat(dist({ probs: P1, hl: TAIL, label: 'p at T = 1' }).map(function (a) { return a; }))
            .concat([
              S.text({ key: 'tailnote', x: 500, y: 490, anchor: 'top', text: '0.0214 + 0.0431 + 0.0353 = ' + f4(TAIL_MASS), size: 15, mono: true, bold: true, tone: 'red' })
            ]);
        }
      },
      {
        chapter: 'Top-k & top-p',
        title: 'First, sort by probability',
        text: '<p>Both tail-cutting methods start the same way: sort the tokens from most to least likely. The bars <b>slide</b> into order — <code>mat, dog, the, cat, on, sat, ran, &lt;eos&gt;</code>. Nothing about their heights has changed.</p>' +
          '<p>Now "the head" is on the left and "the tail" on the right, and cutting the tail just means drawing a line somewhere and dropping everything to its right. The two methods differ only in <i>where</i> they draw the line.</p>',
        scene: function () {
          return [title('Sorted: most likely on the left')]
            .concat(dist({ probs: P1, order: ORD, label: 'p at T = 1, sorted' }));
        }
      },
      {
        chapter: 'Top-k & top-p',
        title: 'Top-k: keep the k best',
        text: '<p><span class="term">Top-k</span> draws the line after a fixed number of tokens. With <b>k = 3</b> we keep <span class="c-green">mat, dog, the</span> and set the other five to zero — they turn <span class="c-red">red</span> and fade.</p>' +
          '<p>The three survivors hold <code>' + TOPK.map(function (i) { return f4(P1[i]); }).join(' + ') + ' = ' + f4(TOPK_MASS) + '</code> of the probability. That no longer adds up to 1, which we fix next.</p>',
        scene: function () {
          return [title('Top-k with k = 3')]
            .concat(dist({ probs: P1, order: ORD, keep: TOPK, cut: 3, cutLabel: 'k = 3', label: 'p at T = 1, sorted' }));
        }
      },
      {
        chapter: 'Top-k & top-p',
        title: 'Renormalise the survivors',
        text: '<p>To <span class="term">renormalise</span>, divide each survivor by their total, ' + f4(TOPK_MASS) + ':</p>' +
          '<ul><li>mat: ' + f4(P1[5]) + ' / ' + f4(TOPK_MASS) + ' = <b>' + f4(PK[5]) + '</b></li>' +
          '<li>dog: ' + f4(P1[6]) + ' / ' + f4(TOPK_MASS) + ' = <b>' + f4(PK[6]) + '</b></li>' +
          '<li>the: ' + f4(P1[1]) + ' / ' + f4(TOPK_MASS) + ' = <b>' + f4(PK[1]) + '</b></li></ul>' +
          '<p>The bars grow, they sum to 1 again, and their <i>ratios</i> are unchanged — mat is still about 2.5× dog. We then sample from these three only.</p>',
        scene: function () {
          return [title('After renormalising: sums to ' + sum(PK).toFixed(4))]
            .concat(dist({ probs: PK, order: ORD, keep: TOPK, cut: 3, cutLabel: 'k = 3', label: 'top-k (k = 3), renormalised' }));
        }
      },
      {
        chapter: 'Top-k & top-p',
        title: 'Top-k\'s problem: k never adapts',
        text: '<p>This is the same top-k = 3 on the T = 2 distribution, which is much flatter. Now the top 3 hold only <b>' + pct(TOPK2_MASS) + '</b>, and the line cuts off <code>cat</code> at ' + f4(P2[2]) + ' — almost exactly as likely as <code>the</code> (' + f4(P2[1]) + ') which was kept.</p>' +
          '<p>The opposite happens when the model is very sure: if one token had 99%, k = 3 would still let two near-zero tokens through.</p>' +
          '<p>A fixed k is too strict when the model is unsure and too loose when it is sure. We want the cut to depend on the shape of the distribution.</p>',
        scene: function () {
          return [title('Flat distribution (T = 2): k = 3 cuts good tokens')]
            .concat(dist({ probs: P2, order: ORD2, keep: ORD2.slice(0, 3), cut: 3, cutLabel: 'k = 3', label: 'p at T = 2, sorted', max: 0.6 }));
        }
      },
      {
        chapter: 'Top-k & top-p',
        title: 'Top-p: keep tokens until the mass reaches p',
        text: '<p><span class="term">Top-p</span> (nucleus sampling) draws the line by <b>probability</b>, not by count. Walk the sorted list adding up probabilities — the <span class="c-teal">teal running total</span> under each label — and stop as soon as the total reaches p.</p>' +
          '<p>With <b>p = 0.8</b>: 0.4754 → 0.6687 → 0.7647 (not yet) → <b>' + f4(CUM1[3]) + '</b> ≥ 0.8, stop. That keeps ' + NUC1.length + ' tokens: mat, dog, the, cat.</p>' +
          '<div class="note warn">The token that <i>crosses</i> the threshold is kept. "cat" pushes the total over 0.8, so it is in. That is why the kept mass (' + f4(NUC1_MASS) + ') is a bit more than p.</div>',
        scene: function () {
          return [title('Top-p with p = 0.8 keeps ' + NUC1.length + ' tokens')]
            .concat(dist({ probs: P1, order: ORD, keep: NUC1, cum: CUM1, cut: NUC1.length, cutLabel: 'cumulative ≥ 0.8', label: 'p at T = 1, sorted · running total in teal' }));
        }
      },
      {
        chapter: 'Top-k & top-p',
        title: 'Renormalise the nucleus',
        text: '<p>Exactly as with top-k: divide the four survivors by their total ' + f4(NUC1_MASS) + '.</p>' +
          '<p>mat → <b>' + f4(PP[5]) + '</b>, dog → <b>' + f4(PP[6]) + '</b>, the → <b>' + f4(PP[1]) + '</b>, cat → <b>' + f4(PP[2]) + '</b>. These four numbers are what we will actually sample from in the last chapter.</p>',
        code: 'order = np.argsort(-p)                 # [5 6 1 2 4 3 7 0]\ncum = np.cumsum(p[order])              # [.4754 .6687 .7647 .8358 ...]\ncut = np.searchsorted(cum, 0.8) + 1    # 4 tokens kept\nkeep = order[:cut]\nq = np.zeros_like(p); q[keep] = p[keep]\nq /= q.sum()                           # renormalise',
        codeTitle: 'top-p in numpy',
        scene: function () {
          return [title('The nucleus, renormalised')]
            .concat(dist({ probs: PP, order: ORD, keep: NUC1, cut: NUC1.length, cutLabel: 'p = 0.8', label: 'top-p (p = 0.8), renormalised' }));
        }
      },
      {
        chapter: 'Top-k & top-p',
        title: 'Top-p adapts: confident model, small nucleus',
        text: '<p>Here is the payoff. The same p = 0.8 on the <b>sharp</b> T = 0.5 distribution: mat alone has ' + f4(P05[5]) + ' — just under 0.8 — and adding dog gives ' + f4(CUM05[1]) + '. Only <b>' + NUC05.length + ' tokens</b> survive.</p>' +
          '<p>On the <b>flat</b> T = 2 distribution (next step) the same p keeps many more. When the model is sure, top-p keeps few options; when it is unsure, it keeps many. That is exactly the behaviour top-k lacked.</p>',
        scene: function () {
          return [title('Sharp distribution (T = 0.5): nucleus = ' + NUC05.length + ' tokens')]
            .concat(dist({ probs: P05, order: ORD05, keep: NUC05, cum: CUM05, cut: NUC05.length, cutLabel: 'cumulative ≥ 0.8', label: 'p at T = 0.5, sorted' }));
        }
      },
      {
        chapter: 'Top-k & top-p',
        title: 'Flat model, big nucleus',
        text: '<p>And on T = 2 the running total crawls up: ' + CUM2.slice(0, NUC2.length).map(f4).join(' → ') + '. It takes <b>' + NUC2.length + ' tokens</b> to reach 0.8, so only the two least likely are cut.</p>' +
          '<p>Same rule, same p — ' + NUC05.length + ' tokens in one case, ' + NUC2.length + ' in the other. That adaptivity is why top-p (often with p ≈ 0.9–0.95) is the default in most chat APIs.</p>',
        deeper: '<p>A newer variant, <b>min-p</b>, keeps every token whose probability is at least some fraction of the top token\'s (e.g. ≥ 0.1 × p_max). It adapts in the same spirit and holds up better at high temperatures.</p>',
        scene: function () {
          return [title('Flat distribution (T = 2): nucleus = ' + NUC2.length + ' tokens')]
            .concat(dist({ probs: P2, order: ORD2, keep: NUC2, cum: CUM2, cut: NUC2.length, cutLabel: 'cumulative ≥ 0.8', label: 'p at T = 2, sorted', max: 0.6 }));
        }
      },

      /* ============ chapter 6: drawing the token ============ */
      {
        chapter: 'Drawing a token',
        title: 'Lay the probabilities end to end',
        text: '<p>We have our final distribution: the top-p nucleus from earlier, 4 tokens summing to 1. How does a computer "pick at random with these chances"?</p>' +
          '<p>Lay the probabilities end to end on a line from 0 to 1. Each token owns a segment as wide as its probability: <span class="c-green">mat</span> owns 0 → ' + DRAW_CUM[0].toFixed(4) + ', dog owns ' + DRAW_CUM[0].toFixed(4) + ' → ' + DRAW_CUM[1].toFixed(4) + ', and so on. The boundaries are just the running total.</p>',
        scene: function () { return stripScene(null); }
      },
      {
        chapter: 'Drawing a token',
        title: 'A random number picks the segment',
        text: '<p>Now draw one uniform random number u between 0 and 1. Here <b>u = ' + U1 + '</b>. It lands past mat\'s boundary (' + DRAW_CUM[0].toFixed(4) + ') but before dog\'s (' + DRAW_CUM[1].toFixed(4) + '), so the sampled token is <span class="c-orange">' + VOCAB[PICK1] + '</span>.</p>' +
          '<p>Yes — sampling just wrote <b>"the cat sat on the ' + VOCAB[PICK1] + '"</b>, even though mat was the favourite. That is not a bug; dog really did have a ' + pct(DRAW_P[1]) + ' chance.</p>',
        code: 'rng = np.random.default_rng(seed=0)\nu = rng.random()        # e.g. 0.62\nnext_id = np.searchsorted(np.cumsum(q), u)\n# shortcut:\nnext_id = rng.choice(len(q), p=q)',
        codeTitle: 'sampling = one random number',
        scene: function () { return stripScene(U1); }
      },
      {
        chapter: 'Drawing a token',
        title: 'Different draw, different token — unless you fix the seed',
        text: '<p>Run it again and u comes out <b>' + U2 + '</b>: that lands in mat\'s segment, so this time we write <span class="c-orange">' + VOCAB[PICK2] + '</span>. Over many draws, each token is chosen in proportion to its segment\'s width.</p>' +
          '<p>The random numbers come from a generator started by a <span class="term">seed</span>. Fix the seed and you get the same u values, so the same text — useful for debugging and tests.</p>' +
          '<div class="note warn">Even with a fixed seed, hosted APIs are often not perfectly reproducible: batching and GPU arithmetic can shift logits by tiny amounts, and a tiny shift near a segment boundary changes the token.</div>',
        scene: function () { return stripScene(U2); }
      },
      {
        chapter: 'Drawing a token',
        title: 'The whole pipeline, in order',
        text: '<p>Every sampler applies the same steps in the same order, once per generated token:</p>' +
          '<ol><li>Get the <span class="c-accent">logits</span> for the last position.</li><li>Optional penalties (e.g. lower the logits of tokens already used, to fight repetition).</li><li>Divide by <b>temperature</b>.</li><li>Cut with <b>top-k</b> and/or <b>top-p</b>.</li><li>Softmax and <b>sample</b>.</li><li><span class="c-green">Append</span> and loop.</li></ol>' +
          '<p>Each box changes only the distribution. The model\'s weights are untouched — which is why you can change these settings per request.</p>',
        deeper: '<p>Libraries usually implement the cuts by setting removed logits to −∞ before the softmax, rather than zeroing probabilities after. exp(−∞) = 0, so the result is identical to "cut, then renormalise".</p>',
        scene: function () {
          var names = [['logits', 'accent'], ['penalties', 'muted'], ['÷ T', 'orange'], ['top-k', 'orange'], ['top-p', 'orange'], ['softmax', 'green'], ['sample', 'green'], ['append', 'accent']];
          var out = [title('logits → penalties → ÷T → top-k → top-p → softmax → sample → append')];
          names.forEach(function (n, i) {
            out.push(S.box({ key: 'pp' + i, x: 76 + i * 121, y: 260, anchor: 'center', w: 100, h: 60, text: n[0], tone: n[1], bold: true, size: 14 }));
            if (i) out.push(S.arrow({ key: 'pa' + i, from: 'pp' + (i - 1) + '@right', to: 'pp' + i + '@left', tone: 'muted', gap: 3 }));
          });
          out.push(S.arrow({ key: 'pl', points: ['pp7@bottom', [923, 380], [76, 380], 'pp0@bottom'], dashed: true, tone: 'orange', label: 'next position: run the model again', labelDy: 14 }));
          out.push(S.box({ key: 'pmodel', x: 76, y: 150, anchor: 'center', w: 100, h: 50, text: 'model', tone: 'purple', size: 14 }));
          out.push(S.arrow({ key: 'pm', from: 'pmodel@bottom', to: 'pp0@top', tone: 'purple' }));
          out.push(S.region({ key: 'preg', x: 135, y: 210, w: 488, h: 100, title: 'decoding settings · no weights change', tone: 'orange' }));
          out.push(note('Everything inside the orange region is a decoding setting you pass per request.', 470));
          return out;
        }
      },
      {
        chapter: 'Drawing a token',
        title: 'When does generation stop?',
        text: '<p>The loop needs an exit. There are three, and generation ends at whichever comes first:</p>' +
          '<ul><li><b>End-of-sequence token.</b> The model itself samples <span class="term">eos</span> — id 0, <code>&lt;eos&gt;</code>, in our vocab. It learned during training to emit it when a text is finished.</li>' +
          '<li><b>Max tokens.</b> A hard cap you set, like <code>max_new_tokens=256</code>. Hitting it cuts the answer mid-sentence.</li>' +
          '<li><b>Stop sequences.</b> A <span class="term">stop sequence</span> is a string such as <code>"\\nUser:"</code>; as soon as it appears, generation stops.</li></ul>' +
          '<div class="note">The eos token is just another bar in the chart. Every step, the model is effectively deciding "one more token, or stop here?"</div>',
        scene: function () {
          var toks = ['the', 'cat', 'sat', 'on', 'the', 'mat', '.', '<eos>'];
          var out = [title('Three ways out of the loop')];
          toks.forEach(function (t, i) {
            out.push(S.token({ key: 'g' + i, x: 150 + i * 100, y: 140, anchor: 'center', text: t, size: 15, tone: i < 5 ? 'accent' : (i === 7 ? 'red' : 'green'), glow: i === 7 || undefined }));
          });
          out.push(S.text({ key: 'gl', x: 500, y: 182, anchor: 'top', text: 'prompt (blue) · generated (green) · stop token (red)', size: 13, tone: 'muted' }));
          out.push(S.box({ key: 's1', x: 190, y: 340, anchor: 'center', w: 270, h: 120, tone: 'red', size: 14, text: '<eos> sampled\nthe model decides\nit is finished', label: '1 · end-of-sequence' }));
          out.push(S.box({ key: 's2', x: 500, y: 340, anchor: 'center', w: 270, h: 120, tone: 'yellow', size: 14, text: 'max_new_tokens = 256\nhard cap — may cut\nmid-sentence', label: '2 · length limit' }));
          out.push(S.box({ key: 's3', x: 810, y: 340, anchor: 'center', w: 270, h: 120, tone: 'yellow', size: 14, text: 'stop = ["\\nUser:"]\nstring match on\nthe decoded text', label: '3 · stop sequence' }));
          return out;
        }
      },
      {
        chapter: 'Drawing a token',
        title: 'In real code',
        text: '<p>Everything from this lesson is a keyword argument. In Hugging Face <code>transformers</code>, <code>generate()</code> runs the loop for you; <code>do_sample=False</code> is greedy, and <code>do_sample=True</code> applies temperature, top-k and top-p in exactly the pipeline order you just saw.</p>' +
          '<p>Hosted APIs expose the same knobs under the same names: <code>temperature</code>, <code>top_p</code>, often <code>top_k</code>, <code>max_tokens</code> and <code>stop</code>.</p>' +
          '<div class="note scale">Each loop iteration is a full forward pass through billions of weights — for one token. The next lesson shows the trick (the KV cache) that keeps this loop from getting slower with every token.</div>',
        scene: function () {
          return [
            title('model.generate() runs the whole loop'),
            S.code({
              key: 'hf', x: 500, y: 80, anchor: 'top', w: 720, h: 380, title: 'generate.py', lang: 'py', hl: [9, 10, 11, 12], size: 14,
              code: 'from transformers import AutoTokenizer, AutoModelForCausalLM\n\ntok = AutoTokenizer.from_pretrained("gpt2")\nmodel = AutoModelForCausalLM.from_pretrained("gpt2")\nids = tok("the cat sat on the", return_tensors="pt").input_ids\n\nout = model.generate(\n    ids,\n    do_sample=True,        # False = greedy\n    temperature=0.7,       # divide logits by T\n    top_k=50,              # keep the 50 best\n    top_p=0.9,             # then the nucleus\n    max_new_tokens=40,     # stop condition 2\n)\nprint(tok.decode(out[0]))'
            })
          ];
        }
      },
      {
        chapter: 'Drawing a token',
        title: 'Choosing settings',
        text: '<p>A practical cheat sheet. There are no universally right values; these are sensible starting points.</p>' +
          '<ul><li><b>Facts, extraction, code, JSON:</b> T = 0 (greedy). You want the same right answer every time.</li>' +
          '<li><b>General chat:</b> T ≈ 0.7, top-p ≈ 0.9. Varied but on-topic.</li>' +
          '<li><b>Brainstorming, fiction:</b> T ≈ 1.0, top-p ≈ 0.95. More surprise, with the nucleus still guarding against the worst of the tail.</li></ul>' +
          '<div class="note warn">Usually tune temperature <i>or</i> top-p, not both at once — they interact (temperature changes the shape that top-p then cuts), which makes their effects hard to reason about.</div>',
        scene: function () {
          return [
            title('Starting points, not rules'),
            S.box({ key: 'c1', x: 190, y: 270, anchor: 'center', w: 270, h: 170, tone: 'accent', size: 15, text: 'T = 0\n(greedy)\n\nfacts · extraction\ncode · JSON', label: 'precise' }),
            S.box({ key: 'c2', x: 500, y: 270, anchor: 'center', w: 270, h: 170, tone: 'green', size: 15, text: 'T ≈ 0.7\ntop-p ≈ 0.9\n\ngeneral chat\nsummaries', label: 'balanced' }),
            S.box({ key: 'c3', x: 810, y: 270, anchor: 'center', w: 270, h: 170, tone: 'orange', size: 15, text: 'T ≈ 1.0\ntop-p ≈ 0.95\n\nbrainstorming\nfiction', label: 'creative' }),
            S.arrow({ key: 'cx', points: [[90, 410], [910, 410]], tone: 'muted', label: 'more randomness →', labelDy: 14 })
          ];
        }
      }
    ],

    summary: [
      'An LLM generates <b>autoregressively</b>: one forward pass → one token → append → repeat. Only the <b>last position\'s</b> vector is used to predict.',
      'The <b>LM head</b> maps that vector to one <b>logit</b> per vocabulary token (1 × d_model · d_model × V → 1 × V); softmax turns logits into a probability distribution.',
      'The model outputs a <b>distribution</b>, not a word. The <b>decoding strategy</b> (greedy, sampling, top-k, top-p) picks the word, and changes no weights.',
      '<b>Temperature</b> divides logits before softmax: T &lt; 1 sharpens, T &gt; 1 flattens, T → 0 is greedy. It never changes the ranking.',
      '<b>Top-k</b> keeps a fixed number of tokens; <b>top-p</b> keeps the smallest set reaching probability p, so it adapts to how confident the model is. Survivors are renormalised.',
      'Sampling is one uniform random number landing in a segment of the cumulative distribution; a fixed <b>seed</b> makes it repeatable. Generation stops on <b>eos</b>, a <b>max-token</b> limit, or a <b>stop sequence</b>.'
    ],

    quiz: [
      {
        q: 'Logits are <code>[1.0, 3.0, 2.0]</code>. You set temperature T = 0.5. Which statement is true?',
        options: ['The token with logit 2.0 may become the most likely', 'The ranking stays the same, but the top token\'s probability goes up', 'All probabilities move closer to 1/3', 'The logits are unchanged; only the sampling step changes'],
        answer: 1,
        why: 'Dividing by 0.5 doubles every logit to [2, 6, 4]. Order is preserved (dividing by a positive number never swaps values), but the gaps double, so softmax gives the leader a bigger share. Values near 1/3 would be high temperature.'
      },
      {
        q: 'Sorted probabilities are <code>[0.50, 0.25, 0.15, 0.06, 0.04]</code>. With top-p = 0.85, how many tokens are kept?',
        options: ['2', '3', '4', '5'],
        answer: 2,
        why: 'Running total: 0.50, 0.75, 0.90. 0.75 is still below 0.85, so the third token is added; 0.90 ≥ 0.85, so we stop. Three tokens are kept.'
      },
      {
        q: 'Why does greedy decoding give the same output every time for the same prompt?',
        options: ['Because the model\'s weights are frozen after training', 'Because it always takes the argmax, so there is no random draw anywhere', 'Because temperature is set to 1', 'Because it uses beam search internally'],
        answer: 1,
        why: 'The forward pass is deterministic, and greedy then takes the single most likely token — no random number is involved. Sampling adds the randomness; frozen weights alone do not make output deterministic.'
      },
      {
        q: 'What is the main advantage of top-p over top-k?',
        options: ['It is faster to compute', 'It never removes the most likely token', 'The number of kept tokens adapts: few when the model is confident, many when it is unsure', 'It makes the output deterministic'],
        answer: 2,
        why: 'Top-k keeps a fixed count no matter the shape of the distribution. Top-p keeps however many tokens it takes to reach probability p — 2 tokens for our sharp T = 0.5 distribution, 6 for the flat T = 2 one, with the same p = 0.8. (Both always keep the top token.)'
      },
      {
        q: 'After top-k removes some tokens, why do we renormalise?',
        options: ['So the surviving probabilities sum to 1 again and can be sampled from', 'To change which token is most likely', 'To undo the temperature', 'Because softmax requires negative numbers'],
        answer: 0,
        why: 'The survivors hold only part of the probability (0.7647 for our top-3). Dividing by that total restores a valid distribution while keeping their ratios — mat is still about 2.5× dog.'
      }
    ]
  });

  /* the 0 → 1 strip of the final distribution, optionally with a random draw */
  function stripScene(u) {
    var X0 = 80, W = 840, Y = 230, H = 80;
    var out = [title(u == null ? 'Each token owns a slice of [0, 1)' : 'u = ' + u + ' → "' + VOCAB[DRAW_ORDER[pickFor(u)]] + '"', u == null ? 'neutral' : 'orange')];
    var start = 0;
    var picked = u == null ? -1 : pickFor(u);
    DRAW_ORDER.forEach(function (i, j) {
      var w = DRAW_P[j] * W;
      out.push(S.box({
        key: 'sg' + i, x: X0 + start * W, y: Y, w: w, h: H, tone: j === picked ? 'orange' : 'green', glow: j === picked || undefined,
        dim: (picked >= 0 && j !== picked) || undefined, mono: true, size: 13, bold: j === picked,
        text: VOCAB[i] + '\n' + DRAW_P[j].toFixed(3), allowOverlap: true
      }));
      start += DRAW_P[j];
    });
    /* tick marks at the boundaries */
    var ticks = [0].concat(DRAW_CUM);
    ticks.forEach(function (c, j) {
      var x = X0 + c * W;
      out.push(S.text({ key: 'tk.' + j, x: x, y: Y + H + 10, anchor: 'top', text: c.toFixed(4), size: 12.5, mono: true, tone: 'muted' }));
    });
    out.push(S.text({ key: 'strip.lbl', x: X0, y: Y - 34, anchor: 'tl', text: 'top-p (p = 0.8) distribution, laid end to end from 0 to 1', size: 14, bold: true, tone: 'green' }));
    if (u != null) {
      var ux = X0 + u * W;
      out.push(S.token({ key: 'u', x: ux, y: 140, anchor: 'center', text: 'u = ' + u.toFixed(2), tone: 'orange', size: 15, glow: true }));
      out.push(S.arrow({ key: 'u.a', points: ['u@bottom', [ux, Y - 2]], tone: 'orange', width: 2.5 }));
      out.push(S.token({ key: 'res', x: 500, y: 470, anchor: 'center', text: 'the cat sat on the ' + VOCAB[DRAW_ORDER[picked]], tone: 'green', size: 17, from: 'sg' + DRAW_ORDER[picked], label: 'sampled continuation' }));
    } else {
      out.push(note('Widths: ' + DRAW_ORDER.map(function (i, j) { return VOCAB[i] + ' ' + DRAW_P[j].toFixed(4); }).join(' · ') + '  (sum 1.0000)', 450));
    }
    return out;
  }
})();
