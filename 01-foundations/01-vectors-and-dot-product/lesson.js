/* Lesson 01-foundations/01 — Vectors & the Dot Product.
   Toy numbers (docs/TOY-NUMBERS.md): a = [2, 1], b = [1, 3] -> a·b = 5, |a| = √5, |b| = √10.
   Every derived number is computed below from those inputs, so text and stage cannot disagree. */

(function () {
  'use strict';

  /* ------------------------------------------------------------------ maths */
  function dot(u, v) { var s = 0; for (var i = 0; i < u.length; i++) s += u[i] * v[i]; return s; }
  function norm(u) { return Math.sqrt(dot(u, u)); }
  function add(u, v) { return u.map(function (x, i) { return x + v[i]; }); }
  function sub(u, v) { return u.map(function (x, i) { return x - v[i]; }); }
  function scale(k, u) { return u.map(function (x) { return k * x; }); }
  function cosSim(u, v) { return dot(u, v) / (norm(u) * norm(v)); }
  function f(x, d) { d = d == null ? 3 : d; var s = x.toFixed(d); return s === '-0.' + '000'.slice(0, d) ? (0).toFixed(d) : s; }
  function deg(r) { return r * 180 / Math.PI; }
  function vs(v) { return '[' + v.join(', ') + ']'; }

  var a = [2, 1], b = [1, 3];
  var AB = dot(a, b);                     // 5
  var NA = norm(a), NB = norm(b);         // 2.236, 3.162
  var SUM = add(a, b);                    // [3, 4]
  var A2 = scale(2, a);                   // [4, 2]
  var NEGA = scale(-1, a);                // [-2, -1]
  var BMA = sub(b, a);                    // [-1, 2]
  var AHAT = scale(1 / NA, a);            // [0.894, 0.447]
  var COS = cosSim(a, b);                 // 0.7071
  var ANGA = deg(Math.atan2(a[1], a[0])); // 26.57
  var ANGB = deg(Math.atan2(b[1], b[0])); // 71.57
  var THETA = ANGB - ANGA;                // 45
  var C_PERP = [-1, 2];                   // a·c = 0
  var D_NEG = scale(-1, b);               // [-1, -3], a·d = -5
  var B2 = scale(2, b);                   // [2, 6]

  /* word embeddings from the shared toy table */
  var EMB = {
    cat: [0.9, 0.1, 0.8, 0.2],
    dog: [0.9, 0.2, 0.7, 0.3],
    mat: [0.8, 0.0, 0.9, 0.1],
    sat: [0.1, 0.9, 0.2, 0.7]
  };
  var CMP = ['dog', 'mat', 'sat'];
  var COSW = CMP.map(function (w) { return cosSim(EMB.cat, EMB[w]); });
  var DOTW = CMP.map(function (w) { return dot(EMB.cat, EMB[w]); });

  /* neuron (lessons 03–06 share it) */
  var NX = [1.0, 2.0], NW = [0.5, -0.25], NBIAS = 0.1;
  var NWX = dot(NW, NX), NZ = NWX + NBIAS;

  /* attention toy: Q[0] for "the" against the three keys */
  var Q0 = [0.2, 0.6];
  var K = [[0.2, 0.6], [1.0, 1.2], [1.0, 0.7]];
  var SC = K.map(function (k) { return dot(Q0, k); });

  /* --------------------------------------------------------------- the plane */
  var OX = 250, OY = 330, U = 56;
  function P(x, y) { return [OX + x * U, OY - y * U]; }
  var XMIN = -3.5, XMAX = 4.5, YMIN = -3.5, YMAX = 4.5;

  function title(S, t, tone) {
    return S.text({ key: 'ttl', x: 500, y: 24, anchor: 'top', text: t, size: 21, bold: true, tone: tone || 'neutral', cls: 'center' });
  }

  function plane(S, opts) {
    opts = opts || {};
    var out = [], i;
    for (i = -3; i <= 4; i++) {
      if (i === 0) continue;
      out.push(S.arrow({ key: 'gx' + i, points: [P(i, YMIN), P(i, YMAX)], head: false, width: 1, tone: 'muted', opacity: 0.28 }));
      out.push(S.arrow({ key: 'gy' + i, points: [P(XMIN, i), P(XMAX, i)], head: false, width: 1, tone: 'muted', opacity: 0.28 }));
    }
    out.push(S.arrow({ key: 'axx', points: [P(XMIN, 0), P(XMAX, 0)], width: 1.6, tone: 'muted' }));
    out.push(S.arrow({ key: 'axy', points: [P(0, YMIN), P(0, YMAX)], width: 1.6, tone: 'muted' }));
    for (i = 1; i <= 4; i++) {
      var px = P(i, 0), py = P(0, i);
      out.push(S.text({ key: 'tx' + i, x: px[0] + 4, y: px[1] + 4, text: String(i), size: 11, tone: 'muted' }));
      out.push(S.text({ key: 'ty' + i, x: py[0] - 6, y: py[1] - 2, anchor: 'right', text: String(i), size: 11, tone: 'muted' }));
    }
    out.push(S.text({ key: 'tO', x: OX - 6, y: OY + 4, anchor: 'tr', text: '0', size: 11, tone: 'muted' }));
    return out;
  }

  /* an arrow from `from` (plane units, default origin) to from+v, plus a name tag near its tip */
  function vec(S, key, v, tone, o) {
    o = o || {};
    var s = o.from || [0, 0];
    var tip = [s[0] + v[0], s[1] + v[1]];
    var L = Math.sqrt(v[0] * v[0] + v[1] * v[1]) || 1;
    var off = o.off == null ? 0.42 : o.off;
    var lp = o.lp || [tip[0] + v[0] / L * off, tip[1] + v[1] / L * off];
    var out = [S.arrow({ key: key, points: [P(s[0], s[1]), P(tip[0], tip[1])], tone: tone, width: o.width || 3, dim: o.dim, dashed: o.dashed, delay: o.delay })];
    if (o.name !== false) {
      var q = P(lp[0], lp[1]);
      out.push(S.token({ key: key + 'L', x: q[0], y: q[1], anchor: 'center', text: o.name || key, tone: tone, size: o.size || 13, dim: o.dim, delay: o.delay }));
    }
    return out;
  }
  function seg(S, key, p0, p1, tone, o) {
    o = o || {};
    return S.arrow({ key: key, points: [P(p0[0], p0[1]), P(p1[0], p1[1])], head: o.head === true, dashed: o.dashed !== false, width: o.width || 2, tone: tone, label: o.label, labelDx: o.labelDx, labelDy: o.labelDy, dim: o.dim, delay: o.delay });
  }

  function va(S, o) { o = o || {}; o.name = o.name || 'a = [2, 1]'; return vec(S, 'va', a, 'accent', o); }
  function vb(S, o) { o = o || {}; o.name = o.name || 'b = [1, 3]'; return vec(S, 'vb', b, 'pink', o); }

  /* a static SVG overlay drawn in plane coordinates (for arcs and circles only) */
  function svgOverlay(S, key, inner) {
    return S.html({
      key: key, x: OX - 3 * U, y: OY - 3 * U, w: 6 * U, h: 6 * U, allowOverlap: true, z: -1,
      html: '<svg width="' + (6 * U) + '" height="' + (6 * U) + '" viewBox="' + (-3 * U) + ' ' + (-3 * U) + ' ' + (6 * U) + ' ' + (6 * U) + '" style="display:block;overflow:visible">' + inner + '</svg>'
    });
  }
  function arcPath(r, a0, a1) {
    var x0 = r * Math.cos(a0 * Math.PI / 180), y0 = -r * Math.sin(a0 * Math.PI / 180);
    var x1 = r * Math.cos(a1 * Math.PI / 180), y1 = -r * Math.sin(a1 * Math.PI / 180);
    return 'M' + x0.toFixed(2) + ' ' + y0.toFixed(2) + ' A' + r + ' ' + r + ' 0 0 0 ' + x1.toFixed(2) + ' ' + y1.toFixed(2);
  }

  /* right-hand column helpers */
  var RX = 760;
  function note(S, y, txt, w) {
    return S.text({ key: 'rn', x: RX, y: y, anchor: 'top', w: w || 400, cls: 'wrap center neutraltext', size: 14, text: txt });
  }
  function eqBox(S, key, y, txt, tone, o) {
    o = o || {};
    return S.box({ key: key, x: RX, y: y, anchor: 'top', w: o.w || 400, h: o.h || 50, text: txt, tone: tone, mono: true, size: o.size || 16, bold: true, label: o.label, sub: o.sub, from: o.from, delay: o.delay });
  }
  function rightVecs(S, o) {
    o = o || {};
    return [
      S.vector({ key: 'aV', x: o.ax || 590, y: o.y || 120, values: a, cell: 54, cellH: 40, tone: 'accent', label: 'a', showShape: '(2,)', hl: o.ahl, focus: !!o.ahl }),
      S.vector({ key: 'bV', x: o.bx || 820, y: o.y || 120, values: b, cell: 54, cellH: 40, tone: 'pink', label: 'b', showShape: '(2,)', hl: o.bhl, focus: !!o.bhl })
    ];
  }

  /* ---------------------------------------------------------- the lesson */
  LV.create({
    glossary: {
      'vector': 'An ordered list of numbers. Position matters: entry 0 always means the same thing. In 2-D it can be drawn as an arrow from the origin.',
      'component': 'One entry of a vector. a = [2, 1] has components 2 and 1.',
      'dimension': 'How many numbers a vector holds. [2, 1] is 2-dimensional; an LLM embedding may be 4096-dimensional.',
      'embedding': 'A vector that a model learns to represent a word, token, image or document, so that similar things get similar vectors.',
      'scalar': 'A single plain number, as opposed to a vector (a list of numbers).',
      'magnitude': 'The length of a vector: √(sum of its squared components). Written |a|.',
      'unit vector': 'A vector of length exactly 1. It keeps only direction. You get one by dividing a vector by its length.',
      'dot product': 'Multiply two equal-length vectors position by position and add the results. One number (a scalar) comes out.',
      'projection': 'The shadow one vector casts onto the line of another, when light shines perpendicular to that line.',
      'orthogonal': 'At right angles (90°). Two vectors are orthogonal exactly when their dot product is 0.',
      'cosine similarity': 'The dot product divided by both lengths. It equals the cosine of the angle between the vectors: 1 = same direction, 0 = unrelated, −1 = opposite.',
      'origin': 'The point [0, 0] where the axes cross. Vectors are drawn starting there.'
    },

    steps: [
      /* ============================ 1. What a vector is ============================ */
      {
        chapter: 'What a vector is',
        title: 'A vector is a list of numbers',
        text: '<p>Here is a house, described by three numbers: <b>3</b> bedrooms, <b>120</b> m² of floor space, <b>15</b> years old.</p>' +
          '<p>Written as one bracketed list, <code>[3, 120, 15]</code>, that is a <span class="term">vector</span>. Each entry is a <span class="term">component</span>.</p>' +
          '<p>Why bother calling a list a "vector"? Because once things are lists of numbers, a computer can compare them, add them and learn from them. ' +
          'Almost everything in machine learning starts by turning the world into vectors like this one.</p>',
        scene: function (S) {
          return [
            title(S, 'A house, as a list of three numbers'),
            S.vector({ key: 'h1', x: 500, y: 250, anchor: 'center', values: [3, 120, 15], cell: 96, cellH: 56, cellSize: 22, tone: 'accent', labels: ['bedrooms', 'area m²', 'age (yrs)'], showShape: 'length 3' }),
            S.text({ key: 'h1n', x: 500, y: 380, anchor: 'top', w: 620, cls: 'wrap center neutraltext', size: 15, text: 'One house  →  one vector. The brackets just mean "these numbers belong together, in this order".' })
          ];
        }
      },
      {
        chapter: 'What a vector is',
        title: 'Every position has a fixed meaning',
        text: '<p>A second house appears: <code>[2, 85, 40]</code>. Because position 1 means "area" in <i>both</i> vectors, we can compare them slot by slot: ' +
          '<span class="c-orange">120 m² vs 85 m²</span>.</p>' +
          '<p>The number of slots is the vector\'s <span class="term">dimension</span>. Both houses are <b>3-dimensional</b> vectors, shape <code>(3,)</code>.</p>' +
          '<div class="note warn">Order is not decoration. <code>[3, 120, 15]</code> and <code>[15, 120, 3]</code> are different houses. Two vectors can only be compared if they use the same slots in the same order.</div>',
        scene: function (S) {
          return [
            title(S, 'Same slots, same order — so we can compare'),
            S.vector({ key: 'h1', x: 500, y: 200, anchor: 'center', values: [3, 120, 15], cell: 96, cellH: 56, cellSize: 22, tone: 'accent', labels: ['bedrooms', 'area m²', 'age (yrs)'], hl: { cols: [1], tone: 'orange' }, focus: true, label: 'house 1' }),
            S.vector({ key: 'h2', x: 500, y: 345, anchor: 'center', values: [2, 85, 40], cell: 96, cellH: 56, cellSize: 22, tone: 'accent', hl: { cols: [1], tone: 'orange' }, focus: true, label: 'house 2', showShape: '(3,)  — 3 dimensions' }),
            S.text({ key: 'h1n', x: 500, y: 450, anchor: 'top', w: 620, cls: 'wrap center neutraltext', size: 15, text: 'Slot 1 is "area" in every house vector, so 120 vs 85 is a meaningful comparison.' })
          ];
        }
      },
      {
        chapter: 'What a vector is',
        title: 'Words become vectors too',
        text: '<p>A language model does the same thing to words. Each word gets a learned vector called an <span class="term">embedding</span>.</p>' +
          '<p>In this course\'s toy vocabulary, <span class="c-accent">cat</span> is <code>[0.9, 0.1, 0.8, 0.2]</code> and <span class="c-accent">dog</span> is <code>[0.9, 0.2, 0.7, 0.3]</code> — 4 dimensions each.</p>' +
          '<p>Unlike the house, nobody chose what each slot means. The model learns the numbers during training, and similar words end up with similar vectors. ' +
          'Notice already that cat and dog look alike, slot by slot.</p>' +
          '<div class="note scale">Real models use far longer vectors: a typical LLM embedding has 768 to 8192 dimensions. Everything in this lesson works identically at that size — there are just more slots.</div>',
        scene: function (S) {
          return [
            title(S, 'An embedding: a word as a vector'),
            S.vector({ key: 'h1', x: 250, y: 150, anchor: 'center', values: [3, 120, 15], cell: 62, cellH: 38, cellSize: 15, tone: 'muted', label: 'house 1' }),
            S.vector({ key: 'h2', x: 250, y: 240, anchor: 'center', values: [2, 85, 40], cell: 62, cellH: 38, cellSize: 15, tone: 'muted', label: 'house 2' }),
            S.vector({ key: 'ecat', x: 650, y: 170, anchor: 'center', values: EMB.cat, cell: 70, cellH: 46, cellSize: 18, digits: 1, tone: 'accent', labels: ['d0', 'd1', 'd2', 'd3'], label: '"cat"', showShape: '(4,)' }),
            S.vector({ key: 'edog', x: 650, y: 300, anchor: 'center', values: EMB.dog, cell: 70, cellH: 46, cellSize: 18, digits: 1, tone: 'accent', label: '"dog"', showShape: '(4,)' }),
            S.text({ key: 'h1n', x: 500, y: 420, anchor: 'top', w: 700, cls: 'wrap center neutraltext', size: 15, text: 'Houses, words, images, documents: once each one is a vector, the same handful of operations works on all of them.' })
          ];
        }
      },
      {
        chapter: 'What a vector is',
        title: 'Two numbers draw an arrow',
        text: '<p>With only two components, a vector can be <b>drawn</b>. Take <span class="c-accent">a = [2, 1]</span>: start at the <span class="term">origin</span> [0, 0], ' +
          'go <span class="c-orange">2 right</span>, then <span class="c-orange">1 up</span>. The arrow from the origin to that point <i>is</i> the vector.</p>' +
          '<p>We will use 2-D pictures for the rest of the lesson because you can see them. Every rule carries over unchanged to 4 or 4096 dimensions — only the picture stops being drawable.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'a = [2, 1] as an arrow')],
            va(S),
            [
              seg(S, 'g1', [0, 0], [2, 0], 'orange', { label: '2 right', labelDy: 14, width: 2.5 }),
              seg(S, 'g2', [2, 0], [2, 1], 'orange', { label: '1 up', labelDx: 26, width: 2.5 }),
              S.vector({ key: 'aV', x: 660, y: 120, values: a, cell: 54, cellH: 40, tone: 'accent', label: 'a', showShape: '(2,)', labels: ['x', 'y'] }),
              note(S, 230, 'Component 0 is how far along the x-axis, component 1 is how far up the y-axis. A list of two numbers and an arrow are the same object, seen two ways.')
            ]);
        }
      },
      {
        chapter: 'What a vector is',
        title: 'Meet b = [1, 3]',
        text: '<p>Our second vector: <span class="c-pink">b = [1, 3]</span> — 1 right, 3 up. It points more steeply than <span class="c-accent">a</span>, and it is longer.</p>' +
          '<p>These two, <code>a = [2, 1]</code> and <code>b = [1, 3]</code>, are the running example for the whole lesson. Keep an eye on them: every operation below is done to exactly these numbers.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'Our two vectors: a and b')],
            va(S), vb(S),
            [
              seg(S, 'g1', [0, 0], [1, 0], 'pink', { width: 2 }),
              seg(S, 'g2', [1, 0], [1, 3], 'pink', { label: '3 up', labelDx: 24, width: 2 })
            ],
            rightVecs(S),
            [note(S, 230, 'a leans right and is fairly flat. b is steep. By the end of this lesson one number will tell us how much they agree.')]);
        }
      },
      {
        chapter: 'What a vector is',
        title: 'Direction and length, not a place',
        text: '<p>The faint arrows are <b>copies of a</b> drawn starting somewhere else. They all go 2 right and 1 up, so they are all the same vector <code>[2, 1]</code>.</p>' +
          '<p>A vector stores only two facts: a <b>direction</b> and a <b>length</b>. We usually draw it from the origin, but it can be slid anywhere. ' +
          'That freedom is what makes the next chapter\'s "tip-to-tail" adding work.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'Same vector, drawn in three places')],
            va(S), vb(S, { dim: true }),
            vec(S, 'ac1', a, 'accent', { from: [-3, -2], width: 2, dashed: true, name: false }),
            vec(S, 'ac2', a, 'accent', { from: [1, -3], width: 2, dashed: true, name: false }),
            rightVecs(S),
            [note(S, 230, 'Every one of these arrows is [2, 1]. Moving an arrow without turning or stretching it does not change the vector.')]);
        }
      },

      /* ============================ 2. Adding and scaling ============================ */
      {
        chapter: 'Adding & scaling',
        title: 'Adding: slot by slot',
        text: '<p>To add two vectors, add matching components: <code>[2, 1] + [1, 3] = [2+1, 1+3] = [3, 4]</code>.</p>' +
          '<p>That is all addition is. It only works when both vectors have the same dimension — there has to be a partner for every slot.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'a + b = [2+1, 1+3] = [3, 4]')],
            va(S), vb(S),
            rightVecs(S),
            [
              S.text({ key: 'plus', x: 769, y: 160, anchor: 'center', text: '+', size: 24, bold: true, tone: 'muted' }),
              eqBox(S, 'sumBox', 230, '[2+1, 1+3] = ' + vs(SUM), 'green', { label: 'add matching slots' }),
              note(S, 320, 'Shapes: (2,) + (2,) → (2,). The result has the same dimension as the inputs.')
            ]);
        }
      },
      {
        chapter: 'Adding & scaling',
        title: 'Adding: tip to tail',
        text: '<p>On the picture, <span class="c-pink">b</span> slides so it starts at the tip of <span class="c-accent">a</span>. ' +
          'Following a then b lands you at <span class="c-green">[3, 4]</span> — exactly the sum we computed.</p>' +
          '<p>Why does this work? Walking 2 right + 1 up, then 1 right + 3 up, is the same as walking 3 right + 4 up in one go. The picture and the arithmetic are the same fact.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'Walk a, then walk b: you arrive at a + b')],
            va(S, { lp: [2.75, 0.7] }), vb(S, { from: [2, 1], lp: [1.2, 3.6] }),
            vec(S, 'vs', SUM, 'green', { name: 'a + b = [3, 4]', lp: [3.6, 4.15], delay: 350 }),
            rightVecs(S),
            [
              S.text({ key: 'plus', x: 769, y: 160, anchor: 'center', text: '+', size: 24, bold: true, tone: 'muted' }),
              eqBox(S, 'sumBox', 230, '[2+1, 1+3] = ' + vs(SUM), 'green', { label: 'add matching slots' }),
              note(S, 320, 'b was slid, not changed: it still goes 1 right and 3 up. It just starts where a ends.')
            ]);
        }
      },
      {
        chapter: 'Adding & scaling',
        title: 'Scaling: stretch, shrink, flip',
        text: '<p>Multiplying a vector by a single number — a <span class="term">scalar</span> — multiplies every component: ' +
          '<code>2 · [2, 1] = [4, 2]</code>, and <code>−1 · [2, 1] = [−2, −1]</code>.</p>' +
          '<p><span class="c-orange">2a</span> points the same way as a but is twice as long. <span class="c-red">−a</span> is the same length, pointing the opposite way. ' +
          'Scaling changes length (and possibly flips), never the line the vector lies on.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'Scaling by 2 and by −1')],
            vec(S, 'va2', A2, 'orange', { name: '2a = [4, 2]', width: 5, lp: [3.6, 2.5] }),
            va(S, { lp: [2.35, 0.3] }),
            vec(S, 'vneg', NEGA, 'red', { name: '−a = [−2, −1]', lp: [-2.3, -1.6] }),
            vb(S, { dim: true }),
            [
              eqBox(S, 'sumBox', 120, '2 · [2, 1] = ' + vs(A2), 'orange', { label: 'every slot × 2' }),
              eqBox(S, 'negBox', 220, '−1 · [2, 1] = [−2, −1]', 'red', { label: 'every slot × (−1)' }),
              note(S, 310, 'Shapes: scalar · (2,) → (2,). Positive scalars keep the direction; negative ones reverse it.')
            ]);
        }
      },
      {
        chapter: 'Adding & scaling',
        title: 'Subtracting: the step from a to b',
        text: '<p>Subtraction is "add the negative": <code>b − a = [1−2, 3−1] = [−1, 2]</code>.</p>' +
          '<p>On the picture, <span class="c-orange">b − a</span> is the arrow that runs <b>from the tip of a to the tip of b</b> — the step you would take to get from one to the other. ' +
          'Check: a + (b − a) = b.</p>' +
          '<div class="note">Hold on to this orange arrow. In chapter 4 it turns out to meet a at exactly a right angle, and that is the reason a·b comes out so neatly.</div>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'b − a = [−1, 2]: from the tip of a to the tip of b')],
            va(S, { lp: [2.75, 0.7] }), vb(S),
            vec(S, 'vbma', BMA, 'orange', { from: [2, 1], name: 'b − a', lp: [1.95, 2.35] }),
            rightVecs(S),
            [
              S.text({ key: 'plus', x: 769, y: 160, anchor: 'center', text: '−', size: 24, bold: true, tone: 'muted' }),
              eqBox(S, 'sumBox', 230, 'b − a = [1−2, 3−1] = ' + vs(BMA), 'orange', { label: 'subtract matching slots', w: 420 }),
              note(S, 320, 'In embedding space, a difference vector is a "direction of change" — e.g. the step from one word\'s meaning towards another\'s.')
            ]);
        }
      },

      /* ============================ 3. Length ============================ */
      {
        chapter: 'Length',
        title: 'Length by Pythagoras',
        text: '<p>How long is <span class="c-accent">a</span>? Its two components form a right triangle: <span class="c-orange">2 along, 1 up</span>. ' +
          'Pythagoras says the long side is √(2² + 1²) = √5 ≈ <b>' + f(NA) + '</b>.</p>' +
          '<p>The length of a vector is called its <span class="term">magnitude</span>, written <code>|a|</code>.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, '|a| = √(2² + 1²) = √5 ≈ ' + f(NA))],
            va(S), vb(S, { dim: true }),
            [
              seg(S, 'g1', [0, 0], [2, 0], 'orange', { label: '2', labelDy: 14, width: 2.5 }),
              seg(S, 'g2', [2, 0], [2, 1], 'orange', { label: '1', labelDx: 14, width: 2.5 }),
              eqBox(S, 'sumBox', 120, '|a| = √(2² + 1²) = √5', 'accent', { label: 'square, add, square-root' }),
              eqBox(S, 'negBox', 210, '≈ ' + f(NA), 'green', { w: 200 }),
              note(S, 300, 'The arrow is the hypotenuse of the orange right triangle. That is all "length of a vector" means.')
            ]);
        }
      },
      {
        chapter: 'Length',
        title: 'The same rule in any dimension',
        text: '<p>Square every component, add them up, take the square root:</p>' +
          '<div class="formula">|v| = √(v₀² + v₁² + … + vₙ₋₁²)</div>' +
          '<p>For <span class="c-pink">b</span>: √(1² + 3²) = √10 ≈ <b>' + f(NB) + '</b>. For the 4-d <span class="c-accent">cat</span> embedding: ' +
          '√(0.81 + 0.01 + 0.64 + 0.04) = √1.5 ≈ <b>' + f(norm(EMB.cat)) + '</b>. No picture is possible for cat, but the arithmetic does not care.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'Square, add, square-root — any number of slots')],
            va(S, { dim: true }), vb(S),
            [
              seg(S, 'g1', [0, 0], [1, 0], 'orange', { label: '1', labelDy: 14, width: 2.5 }),
              seg(S, 'g2', [1, 0], [1, 3], 'orange', { label: '3', labelDx: 14, width: 2.5 }),
              eqBox(S, 'sumBox', 120, '|b| = √(1² + 3²) = √10 ≈ ' + f(NB), 'pink', { label: '2 dimensions', w: 420 }),
              eqBox(S, 'negBox', 220, '|cat| = √1.5 ≈ ' + f(norm(EMB.cat)), 'accent', { label: '4 dimensions: √(0.9² + 0.1² + 0.8² + 0.2²)', w: 420 }),
              note(S, 310, 'b is longer than a (3.162 vs 2.236), which you can see on the grid.')
            ]);
        }
      },
      {
        chapter: 'Length',
        title: 'Unit vectors keep only direction',
        text: '<p>Divide a vector by its own length and you get a <span class="term">unit vector</span> — same direction, length exactly 1:</p>' +
          '<div class="formula">â = a / |a| = [2, 1] / ' + f(NA) + ' = [' + f(AHAT[0]) + ', ' + f(AHAT[1]) + ']</div>' +
          '<p>The <span class="c-green">green arrow</span> ends on the dashed circle of radius 1. Doing this is called <b>normalising</b>. ' +
          'It throws away "how big" and keeps "which way" — exactly what we will want when we compare meanings in chapter 5.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'Normalising: a / |a| has length 1')],
            [svgOverlay(S, 'circ', '<circle cx="0" cy="0" r="' + U + '" fill="none" stroke="var(--t-green)" stroke-width="1.5" stroke-dasharray="5 4" opacity=".75"/>')],
            va(S, { dim: true }), vb(S, { dim: true }),
            vec(S, 'vhat', AHAT, 'green', { name: 'â', width: 4, lp: [1.15, 0.2] }),
            [
              eqBox(S, 'sumBox', 120, 'â = [' + f(AHAT[0]) + ', ' + f(AHAT[1]) + ']', 'green', { label: 'a divided by ' + f(NA) }),
              eqBox(S, 'negBox', 220, '|â| = √(' + f(AHAT[0]) + '² + ' + f(AHAT[1]) + '²) = ' + f(norm(AHAT)), 'green', { label: 'check the length', w: 420, size: 15 }),
              note(S, 310, 'The dashed circle is every point at distance 1 from the origin. Every unit vector ends somewhere on it.')
            ]);
        }
      },

      /* ============================ 4. The dot product ============================ */
      {
        chapter: 'The dot product',
        title: 'Step 1: multiply matching slots',
        text: '<p>Now the most important operation in this course: the <span class="term">dot product</span>, written <code>a · b</code>.</p>' +
          '<p>Line the two vectors up and multiply each pair of matching components: <span class="c-orange">2 × 1 = 2</span> and <span class="c-orange">1 × 3 = 3</span>.</p>' +
          '<p>Same pairing as addition — slot 0 with slot 0, slot 1 with slot 1 — but multiplying instead of adding.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'a · b, step 1: multiply the pairs')],
            va(S), vb(S),
            rightVecs(S, { ahl: { cols: [0, 1], tone: 'orange' }, bhl: { cols: [0, 1], tone: 'orange' } }),
            [
              S.text({ key: 'plus', x: 769, y: 160, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
              S.token({ key: 'p0', x: 654, y: 240, anchor: 'center', text: '2 × 1 = ' + a[0] * b[0], tone: 'orange', size: 17, mono: true, label: 'slot 0' }),
              S.token({ key: 'p1', x: 884, y: 240, anchor: 'center', text: '1 × 3 = ' + a[1] * b[1], tone: 'orange', size: 17, mono: true, label: 'slot 1' }),
              S.arrow({ key: 'ap0', from: 'aV[0]', to: 'p0', tone: 'orange', dashed: true }),
              S.arrow({ key: 'ap1', from: 'bV[1]', to: 'p1', tone: 'orange', dashed: true })
            ]);
        }
      },
      {
        chapter: 'The dot product',
        title: 'Step 2: add the products — one number',
        text: '<p>Add the products: <code>2 + 3 = <b>5</b></code>. So <span class="c-green">a · b = 5</span>.</p>' +
          '<div class="formula">a · b = a₀b₀ + a₁b₁ + … = Σ aᵢbᵢ</div>' +
          '<p>Two vectors went in, a single number — a <span class="term">scalar</span> — came out. Shapes: <code>(2,) · (2,) → scalar</code>. ' +
          'For 4096-d vectors it is 4096 multiplies and one long sum; the recipe never changes.</p>',
        code: 'a = [2, 1]\nb = [1, 3]\ntotal = 0\nfor i in range(len(a)):\n    total += a[i] * b[i]   # 2*1, then 1*3\nprint(total)               # 5',
        codeTitle: 'the dot product, by hand',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'a · b = 2×1 + 1×3 = 5')],
            va(S), vb(S),
            rightVecs(S, { ahl: { cols: [0, 1], tone: 'orange' }, bhl: { cols: [0, 1], tone: 'orange' } }),
            [
              S.text({ key: 'plus', x: 769, y: 160, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
              S.token({ key: 'p0', x: 654, y: 240, anchor: 'center', text: '2 × 1 = 2', tone: 'orange', size: 17, mono: true, label: 'slot 0' }),
              S.token({ key: 'p1', x: 884, y: 240, anchor: 'center', text: '1 × 3 = 3', tone: 'orange', size: 17, mono: true, label: 'slot 1' }),
              eqBox(S, 'dotBox', 330, '2 + 3 = ' + AB, 'green', { sub: 'add the products', w: 260, h: 58, size: 22, from: 'p1' }),
              S.arrow({ key: 'ap0', from: 'p0@bottom', to: 'dotBox@top', tone: 'green' }),
              S.arrow({ key: 'ap1', from: 'p1@bottom', to: 'dotBox@top', tone: 'green' }),
              note(S, 440, 'One number out. Two lists of 2 in → one scalar: 5.')
            ]);
        }
      },
      {
        chapter: 'The dot product',
        title: 'The lengths must match',
        text: '<p>What is <code>[2, 1] · [1, 3, 5]</code>? There is no partner for the <span class="c-red">5</span>, so the question has no answer.</p>' +
          '<div class="note warn">The dot product (like addition) needs two vectors of the <b>same dimension</b>. In numpy this is the error ' +
          '<code>shapes (2,) and (3,) not aligned</code>. When it appears, a vector came from the wrong place or was built with the wrong size — check the shapes before anything else.</div>',
        scene: function (S) {
          return plane(S, { dim: true }).concat(
            [title(S, 'Mismatched lengths: no dot product', 'red')],
            va(S, { dim: true }), vb(S, { dim: true }),
            [
              S.vector({ key: 'aV', x: 580, y: 120, values: a, cell: 54, cellH: 40, tone: 'accent', label: 'a', showShape: '(2,)' }),
              S.vector({ key: 'bV', x: 780, y: 120, values: [1, 3, 5], cell: 54, cellH: 40, tone: 'pink', label: 'c', showShape: '(3,)', hl: { cols: [2], tone: 'red' } }),
              S.text({ key: 'plus', x: 740, y: 140, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
              eqBox(S, 'dotBox', 240, 'ValueError: shapes (2,) and (3,) not aligned', 'red', { label: 'what numpy says', w: 420, size: 13.5 }),
              note(S, 330, 'The 5 has nothing to multiply with. Shapes must agree: (n,) · (n,).')
            ]);
        }
      },
      {
        chapter: 'The dot product',
        title: 'Order does not matter, and a · a = |a|²',
        text: '<p>Swap the order: <code>b · a = 1×2 + 3×1 = 5</code>. Same answer — multiplication of each pair does not care which comes first.</p>' +
          '<p>Now dot a vector with <i>itself</i>: <code>a · a = 2×2 + 1×1 = 5</code>. That is the number under the square root in the length formula. ' +
          'So <b>|a| = √(a · a)</b>. Length is just a dot product in disguise.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'b · a = a · b,   and   a · a = |a|²')],
            va(S), vb(S),
            rightVecs(S),
            [
              S.text({ key: 'plus', x: 769, y: 160, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
              eqBox(S, 'dotBox', 230, 'b · a = 1×2 + 3×1 = ' + dot(b, a), 'green', { label: 'swap the order', w: 400 }),
              eqBox(S, 'negBox', 330, 'a · a = 2×2 + 1×1 = ' + dot(a, a) + ' = |a|²', 'accent', { label: 'a vector with itself', w: 400 }),
              note(S, 420, 'So √(a · a) = √5 ≈ ' + f(NA) + ', the length we found with Pythagoras.')
            ]);
        }
      },
      {
        chapter: 'The dot product',
        title: 'The geometric view: lengths × cos(angle)',
        text: '<p>The same number has a second, geometric meaning:</p>' +
          '<div class="formula">a · b = |a| · |b| · cos θ</div>' +
          '<p>θ is the angle between the arrows. a points at ' + f(ANGA, 1) + '°, b at ' + f(ANGB, 1) + '°, so θ = <b>' + f(THETA, 0) + '°</b>. ' +
          'Check: ' + f(NA) + ' × ' + f(NB) + ' × cos 45° = ' + f(NA * NB) + ' × ' + f(Math.cos(THETA * Math.PI / 180), 4) + ' = <b>' + f(NA * NB * Math.cos(THETA * Math.PI / 180), 3) + '</b>. ' +
          'The slot-by-slot recipe and the lengths-and-angle formula always agree.</p>' +
          '<p>Why care? Because it says the dot product is big when the vectors are <b>long</b> and point the <b>same way</b> (cos θ near 1).</p>',
        deeper: '<p>Why do the two formulas agree? Rotate the picture so a lies along the x-axis — rotating changes no lengths and no angles, so neither side of the formula changes. ' +
          'Now a = [|a|, 0], and b = [|b| cos θ, |b| sin θ]. The slot-by-slot recipe gives |a|·|b| cos θ + 0·|b| sin θ = |a||b| cos θ.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'a · b = |a| |b| cos θ   (θ = 45°)')],
            [svgOverlay(S, 'arc', '<path d="' + arcPath(1.05 * U, ANGA, ANGB) + '" fill="none" stroke="var(--t-orange)" stroke-width="2.5"/>')],
            va(S), vb(S),
            [
              S.text({ key: 'thL', x: P(0.95, 0.92)[0], y: P(0.95, 0.92)[1], anchor: 'center', text: 'θ', size: 16, bold: true, tone: 'orange' }),
              eqBox(S, 'dotBox', 120, f(NA) + ' × ' + f(NB) + ' × cos 45°', 'orange', { label: '|a| × |b| × cos θ', w: 400 }),
              eqBox(S, 'negBox', 220, f(NA * NB) + ' × ' + f(COS, 4) + ' = ' + f(NA * NB * COS, 3), 'green', { label: 'same 5 as 2×1 + 1×3', w: 400 }),
              note(S, 310, 'Two routes to one number: multiply slots and add, or multiply lengths and the cosine of the angle.')
            ]);
        }
      },
      {
        chapter: 'The dot product',
        title: 'The dot product as a shadow',
        text: '<p>Shine a light straight down onto the line through <span class="c-accent">a</span>. ' +
          'The shadow of <span class="c-pink">b</span> is its <span class="term">projection</span> onto a.</p>' +
          '<p>Here the shadow ends exactly at a\'s tip, because the drop line — our old friend <span class="c-orange">b − a = [−1, 2]</span> — meets a at a right angle: ' +
          'a · (b − a) = 2×(−1) + 1×2 = <b>' + dot(a, BMA) + '</b>. So the shadow is √5 long.</p>' +
          '<div class="formula">a · b = |a| × (length of b\'s shadow on a) = √5 × √5 = 5</div>' +
          '<div class="note analogy">The dot product asks: "how much of b goes in a\'s direction?" — then scales that by how long a is. A sideways push on a door does nothing; only the part of the push along the swing direction counts.</div>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'b\'s shadow on a is √5 long, so a · b = √5 × √5')],
            [seg(S, 'line', [-2.4, -1.2], [4.2, 2.1], 'muted', { width: 1.5 })],
            vec(S, 'vshadow', a, 'green', { name: false, width: 9 }),
            va(S, { lp: [2.7, 0.6] }), vb(S),
            vec(S, 'vbma', BMA, 'orange', { from: [2, 1], name: 'drop line (90°)', lp: [2.85, 2.2], width: 2, dashed: true }),
            [
              eqBox(S, 'dotBox', 120, 'a · (b − a) = −2 + 2 = 0', 'orange', { label: 'the drop line is at 90° to a', w: 400 }),
              eqBox(S, 'negBox', 220, '√5 × √5 = ' + AB, 'green', { label: '|a| × shadow length', w: 400 }),
              note(S, 310, 'The thick green band is the shadow. In general the shadow length is (a · b) / |a|.')
            ]);
        }
      },

      /* ============================ 5. Similarity ============================ */
      {
        chapter: 'Measuring similarity',
        title: 'The sign says which way',
        text: '<p>Three new partners for <span class="c-accent">a</span>:</p>' +
          '<ul><li><span class="c-green">b = [1, 3]</span>, 45° away: a · b = <b>' + dot(a, b) + '</b> — positive, they broadly agree.</li>' +
          '<li><span class="c-muted">c = [−1, 2]</span>, exactly 90° away: a · c = −2 + 2 = <b>' + dot(a, C_PERP) + '</b>. Vectors with dot product 0 are <span class="term">orthogonal</span>.</li>' +
          '<li><span class="c-red">d = [−1, −3]</span>, pointing back: a · d = −1 − 3 = <b>' + dot(a, D_NEG) + '</b> — negative, they disagree.</li></ul>' +
          '<p>That is just cos θ at work: positive below 90°, zero at 90°, negative beyond.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'Positive, zero, negative')],
            va(S),
            vec(S, 'vb', b, 'green', { name: 'b' }),
            vec(S, 'vc', C_PERP, 'muted', { name: 'c' }),
            vec(S, 'vd', D_NEG, 'red', { name: 'd' }),
            [
              eqBox(S, 'dotBox', 110, 'a · b = 2 + 3 = ' + dot(a, b), 'green', { label: 'less than 90° apart', w: 380, h: 46 }),
              eqBox(S, 'negBox', 200, 'a · c = −2 + 2 = ' + dot(a, C_PERP), 'muted', { label: 'exactly 90°: orthogonal', w: 380, h: 46 }),
              eqBox(S, 'sumBox', 290, 'a · d = −1 − 3 = ' + dot(a, D_NEG), 'red', { label: 'more than 90° apart', w: 380, h: 46 }),
              note(S, 370, 'The sign alone tells you whether two vectors point roughly together, sideways, or against each other.')
            ]);
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Try it: rotate b',
        text: '<p>Drag the slider to swing <span class="c-pink">b</span> around the origin. Its length stays √10; only its direction changes.</p>' +
          '<p>Watch the dot product: it peaks at <b>' + f(NA * NB, 2) + '</b> when b lines up with a (θ = 0°), passes through <b>0</b> at θ = 90°, ' +
          'and bottoms out at <b>−' + f(NA * NB, 2) + '</b> when b points the opposite way.</p>' +
          '<p>Every one of those values is computed live, slot by slot.</p>',
        scene: function (S, ctx) {
          var ang = ctx.state.bang == null ? ANGB : ctx.state.bang;
          var r = ang * Math.PI / 180;
          var bb = [NB * Math.cos(r), NB * Math.sin(r)];
          var d = dot(a, bb);
          var th = ((ang - ANGA) % 360 + 360) % 360; if (th > 180) th = 360 - th;
          var tone = d > 0.05 ? 'green' : (d < -0.05 ? 'red' : 'muted');
          return plane(S).concat(
            [title(S, 'Swing b around and watch a · b')],
            [svgOverlay(S, 'circ', '<circle cx="0" cy="0" r="' + (NB * U).toFixed(1) + '" fill="none" stroke="var(--t-muted)" stroke-width="1" stroke-dasharray="3 5" opacity=".7"/>')],
            va(S),
            vec(S, 'vb', bb, 'pink', { name: 'b', off: 0.3 }),
            [
              S.html({
                key: 'ui', x: 560, y: 100, w: 400, h: 70,
                html: '<div style="font-size:13px;font-weight:600;margin-bottom:6px">direction of b: <span id="bangv">71.6</span>°</div>' +
                  '<input id="bang" type="range" min="0" max="360" step="0.5" value="71.6" style="width:100%">'
              }),
              eqBox(S, 'dotBox', 210, '[2, 1] · [' + f(bb[0], 2) + ', ' + f(bb[1], 2) + ']', 'pink', { label: 'b now', w: 400, size: 15 }),
              eqBox(S, 'negBox', 310, 'a · b = ' + f(d, 2), tone, { label: '2 × ' + f(bb[0], 2) + ' + 1 × ' + f(bb[1], 2), w: 400, size: 20 }),
              eqBox(S, 'sumBox', 410, 'θ = ' + f(th, 1) + '°    cos θ = ' + f(Math.cos(th * Math.PI / 180), 3), 'orange', { label: 'angle between a and b', w: 400, size: 15 })
            ]);
        },
        onEnter: function (ctx) {
          var el = ctx.el('ui');
          if (!el) return;
          var s = el.querySelector('#bang'), out = el.querySelector('#bangv');
          if (!s) return;
          var v = ctx.state.bang == null ? ANGB : ctx.state.bang;
          s.value = String(v); out.textContent = v.toFixed(1);
          function onInput() { ctx.state.bang = parseFloat(s.value); out.textContent = ctx.state.bang.toFixed(1); ctx.refresh(); }
          s.addEventListener('input', onInput);
          return function () { s.removeEventListener('input', onInput); };
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Longer vectors inflate the score',
        text: '<p>Double b: <span class="c-orange">2b = [2, 6]</span>. It points in <i>exactly</i> the same direction as b, so it agrees with a no more and no less. ' +
          'Yet <code>a · 2b = 2×2 + 1×6 = <b>' + dot(a, B2) + '</b></code> — twice as big.</p>' +
          '<div class="note warn">A large dot product can mean "very similar direction" <b>or</b> just "very long vectors". On its own, the raw dot product mixes the two. ' +
          'If you want to measure only direction — "do these mean the same thing?" — you have to remove the lengths.</div>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'Same direction, twice the dot product')],
            vec(S, 'vb2', B2, 'orange', { name: '2b = [2, 6]', lp: [1.55, 4.3], width: 5 }),
            va(S), vb(S, { lp: [0.4, 3.1] }),
            [
              eqBox(S, 'dotBox', 120, 'a · b = ' + AB, 'pink', { label: 'the original', w: 400 }),
              eqBox(S, 'negBox', 220, 'a · 2b = 4 + 6 = ' + dot(a, B2), 'orange', { label: 'same direction, twice as long', w: 400 }),
              note(S, 310, '2b reaches y = 6, past the top of the grid — length grew, direction did not.')
            ]);
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Cosine similarity: divide the lengths out',
        text: '<p>Rearrange the geometric formula and the angle pops out on its own:</p>' +
          '<div class="formula">cos θ = (a · b) / (|a| · |b|)</div>' +
          '<p>This is <span class="term">cosine similarity</span>. For a and b: <code>' + AB + ' / (' + f(NA) + ' × ' + f(NB) + ') = ' + AB + ' / ' + f(NA * NB) + ' = <b>' + f(COS, 4) + '</b></code>. ' +
          'For a and 2b: <code>' + dot(a, B2) + ' / (' + f(NA) + ' × ' + f(norm(B2)) + ') = <b>' + f(cosSim(a, B2), 4) + '</b></code>. Identical — length no longer matters.</p>' +
          '<p>It always lies between <b>−1</b> (opposite) and <b>1</b> (same direction), with <b>0</b> meaning orthogonal. ' +
          'Equivalently: normalise both vectors to unit length first, then take an ordinary dot product.</p>',
        scene: function (S) {
          return plane(S).concat(
            [title(S, 'cos θ = a · b / (|a| |b|) = ' + f(COS, 4))],
            vec(S, 'vb2', B2, 'orange', { name: '2b', lp: [1.15, 4.3], width: 5 }),
            va(S), vb(S, { lp: [0.4, 3.1] }),
            [
              eqBox(S, 'dotBox', 120, '5 / (' + f(NA) + ' × ' + f(NB) + ') = ' + f(COS, 4), 'green', { label: 'cosine similarity of a and b', w: 420 }),
              eqBox(S, 'negBox', 220, '10 / (' + f(NA) + ' × ' + f(norm(B2)) + ') = ' + f(cosSim(a, B2), 4), 'green', { label: 'cosine similarity of a and 2b', w: 420 }),
              note(S, 310, '0.7071 is cos 45°. Cosine similarity reads the angle straight off the vectors, ignoring how long they are.')
            ]);
        }
      },
      {
        chapter: 'Measuring similarity',
        title: 'Similar words point the same way',
        text: '<p>Back to the 4-d embeddings. Compare <span class="c-accent">cat</span> with three other words using cosine similarity:</p>' +
          '<ul><li>cat · dog = ' + f(DOTW[0], 2) + ', cosine <b>' + f(COSW[0]) + '</b></li>' +
          '<li>cat · mat = ' + f(DOTW[1], 2) + ', cosine <b>' + f(COSW[1]) + '</b></li>' +
          '<li>cat · sat = ' + f(DOTW[2], 2) + ', cosine <b>' + f(COSW[2]) + '</b></li></ul>' +
          '<p>The nouns cluster close to 1; the verb "sat" is much further away. The model was never told "cat and dog are both animals" — it learned vectors whose directions encode that.</p>' +
          '<div class="note scale">This is exactly how semantic search and RAG retrieval work: embed the question, embed every document chunk, and rank the chunks by cosine similarity with the question. You will see it again in the RAG section.</div>',
        scene: function (S) {
          return [
            title(S, 'Cosine similarity between word embeddings'),
            S.vector({ key: 'ecat', x: 70, y: 120, values: EMB.cat, cell: 58, cellH: 38, digits: 1, tone: 'accent', label: '"cat"' }),
            S.vector({ key: 'edog', x: 70, y: 210, values: EMB.dog, cell: 58, cellH: 38, digits: 1, tone: 'muted', label: '"dog"' }),
            S.vector({ key: 'emat', x: 70, y: 300, values: EMB.mat, cell: 58, cellH: 38, digits: 1, tone: 'muted', label: '"mat"' }),
            S.vector({ key: 'esat', x: 70, y: 390, values: EMB.sat, cell: 58, cellH: 38, digits: 1, tone: 'muted', label: '"sat"' }),
            S.bars({ key: 'cb', x: 520, y: 110, w: 400, h: 300, values: COSW, labels: ['dog', 'mat', 'sat'], max: 1, tone: 'green', hl: 0, digits: 3, label: 'cosine similarity with "cat"' }),
            S.text({ key: 'h1n', x: 500, y: 500, anchor: 'top', w: 820, cls: 'wrap center neutraltext', size: 14, text: 'Same direction → near 1. The nouns cat, dog and mat sit together; the verb sat points elsewhere.' })
          ];
        }
      },

      /* ============================ 6. Dot products in AI ============================ */
      {
        chapter: 'Dot products in AI',
        title: 'A neuron is a dot product',
        text: '<p>The basic unit of a neural network — a neuron — takes an input vector <span class="c-accent">x</span>, dots it with a learned weight vector ' +
          '<span class="c-purple">w</span>, and adds a bias <span class="c-purple">b</span>:</p>' +
          '<div class="formula">z = w · x + b = 0.5×1.0 + (−0.25)×2.0 + 0.1 = ' + f(NWX, 1) + ' + 0.1 = ' + f(NZ, 1) + '</div>' +
          '<p>The weights say how much the neuron cares about each input. The dot product scores how well the input matches what the neuron is "looking for". ' +
          'Lesson 3 builds a whole network out of exactly this.</p>',
        scene: function (S) {
          return [
            title(S, 'z = w · x + b'),
            S.vector({ key: 'nx', x: 180, y: 160, values: NX, cell: 70, cellH: 46, digits: 1, tone: 'accent', label: 'input x', showShape: '(2,)' }),
            S.vector({ key: 'nw', x: 400, y: 160, values: NW, cell: 70, cellH: 46, digits: 2, tone: 'purple', label: 'weights w', showShape: '(2,)' }),
            S.token({ key: 'nb', x: 690, y: 183, anchor: 'center', text: 'bias b = 0.1', tone: 'purple', size: 16, mono: true }),
            S.text({ key: 'nd', x: 365, y: 183, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.text({ key: 'np', x: 600, y: 183, anchor: 'center', text: '+', size: 24, bold: true, tone: 'muted' }),
            S.box({ key: 'nwork', x: 500, y: 290, anchor: 'top', w: 560, h: 56, text: '0.5×1.0 + (−0.25)×2.0 = ' + f(NWX, 1), tone: 'orange', mono: true, size: 17, bold: true, label: 'the dot product w · x' }),
            S.box({ key: 'nz', x: 500, y: 400, anchor: 'top', w: 260, h: 56, text: 'z = ' + f(NWX, 1) + ' + 0.1 = ' + f(NZ, 1), tone: 'green', mono: true, size: 18, bold: true, from: 'nwork' }),
            S.arrow({ key: 'nar', from: 'nwork', to: 'nz', tone: 'green' })
          ];
        }
      },
      {
        chapter: 'Dot products in AI',
        title: 'Attention scores are dot products',
        text: '<p>Inside a transformer, each word asks a question (its <b>query</b> vector) and every word offers a label (its <b>key</b> vector). ' +
          'How much word 0 ("the") should pay attention to each word is scored with a dot product:</p>' +
          '<div class="formula">score = query · key</div>' +
          '<p>With the course\'s toy numbers, the query for "the" is <code>[0.2, 0.6]</code>. Against the key for "cat", <code>[1.0, 1.2]</code>: ' +
          '<code>0.2×1.0 + 0.6×1.2 = <b>' + f(SC[1], 2) + '</b></code>. A bigger score means "these two words are relevant to each other".</p>' +
          '<p>You will meet query, key and value properly in the self-attention lesson. For now: it is the dot product you just learned.</p>',
        scene: function (S) {
          return [
            title(S, 'One attention score = one dot product'),
            S.vector({ key: 'q0', x: 150, y: 180, values: Q0, cell: 70, cellH: 46, digits: 1, tone: 'accent', label: 'query of "the"', showShape: '(2,)' }),
            S.vector({ key: 'k1', x: 430, y: 180, values: K[1], cell: 70, cellH: 46, digits: 1, tone: 'purple', label: 'key of "cat"', showShape: '(2,)' }),
            S.text({ key: 'nd', x: 375, y: 203, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.box({ key: 'nwork', x: 500, y: 310, anchor: 'top', w: 480, h: 56, text: '0.2×1.0 + 0.6×1.2 = ' + f(SC[1], 2), tone: 'orange', mono: true, size: 18, bold: true, label: 'multiply the pairs, add' }),
            S.box({ key: 'nz', x: 500, y: 420, anchor: 'top', w: 240, h: 56, text: 'score = ' + f(SC[1], 2), tone: 'green', mono: true, size: 18, bold: true, from: 'nwork' }),
            S.arrow({ key: 'nar', from: 'nwork', to: 'nz', tone: 'green' })
          ];
        }
      },
      {
        chapter: 'Dot products in AI',
        title: 'Many dot products at once',
        text: '<p>"the" needs a score against <i>every</i> word, not just "cat". That is three dot products, one per key:</p>' +
          '<ul><li>query · key of "the" <code>[0.2, 0.6]</code> → ' + f(SC[0], 2) + '</li>' +
          '<li>query · key of "cat" <code>[1.0, 1.2]</code> → ' + f(SC[1], 2) + '</li>' +
          '<li>query · key of "sat" <code>[1.0, 0.7]</code> → ' + f(SC[2], 2) + '</li></ul>' +
          '<p>Stack the keys as rows of a grid and you have just done <b>a vector times a matrix</b>: shape <code>(2,) · (3 keys × 2) → (3,)</code> scores. ' +
          'Do it for every query at once and it is a full <b>matrix multiplication</b> — which is the whole of the next lesson.</p>',
        scene: function (S) {
          return [
            title(S, 'One query against every key'),
            S.vector({ key: 'q0', x: 120, y: 230, values: Q0, cell: 70, cellH: 46, digits: 1, tone: 'accent', label: 'query of "the"', showShape: '(2,)' }),
            S.matrix({ key: 'K', x: 400, y: 180, data: K, cell: 70, cellH: 46, digits: 1, tone: 'purple', label: 'keys', rowLabels: ['the', 'cat', 'sat'], showShape: '3 × 2' }),
            S.text({ key: 'nd', x: 335, y: 272, anchor: 'center', text: '·', size: 30, bold: true, tone: 'muted' }),
            S.vector({ key: 'sc', x: 720, y: 180, vertical: true, values: SC, cell: 80, cellH: 46, digits: 2, tone: 'green', label: 'scores', showShape: '(3,)', hl: { cells: [[1, 0]], tone: 'green' } }),
            S.arrow({ key: 'sa0', from: 'K[0][1]', to: 'sc[0]', tone: 'green', dashed: true }),
            S.arrow({ key: 'sa1', from: 'K[1][1]', to: 'sc[1]', tone: 'green', dashed: true }),
            S.arrow({ key: 'sa2', from: 'K[2][1]', to: 'sc[2]', tone: 'green', dashed: true }),
            S.text({ key: 'h1n', x: 500, y: 450, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 14, text: 'Each score is the query dotted with one row of the key grid. Three rows → three dot products → three scores.' })
          ];
        }
      },
      {
        chapter: 'Dot products in AI',
        title: 'In code: numpy does it in one line',
        text: '<p>Nobody writes the loop in practice. numpy (and PyTorch, with the same names) has all of this built in, and runs it in fast compiled code.</p>' +
          '<ul><li><code>a @ b</code> or <code>np.dot(a, b)</code> — the dot product</li>' +
          '<li><code>np.linalg.norm(a)</code> — the length √(a·a)</li>' +
          '<li>cosine similarity is one line on top of those two</li></ul>' +
          '<div class="note scale">An LLM with 4096-dimensional vectors does a 4096-term dot product for every neuron, every attention score, every token — billions of them per word it generates. ' +
          'GPUs exist to do exactly this, thousands of dot products in parallel.</div>',
        code: 'import numpy as np\na = np.array([2, 1]); b = np.array([1, 3])\nprint(a @ b)                      # 5\nprint(np.linalg.norm(a))          # 2.236\nprint(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))  # 0.7071',
        codeTitle: 'numpy',
        scene: function (S) {
          return [
            title(S, 'Everything in this lesson, in numpy'),
            S.code({
              key: 'cd', x: 80, y: 90, w: 840, h: 330, title: 'vectors.py', lang: 'py', hl: [6],
              code: 'import numpy as np\n\na = np.array([2, 1])\nb = np.array([1, 3])\n\nprint(a @ b)                    # ' + AB + '      dot product\nprint(np.dot(a, b))             # ' + AB + '      same thing\nprint(np.linalg.norm(a))        # ' + f(NA) + '  |a| = sqrt(a @ a)\nprint(a + b, 2 * a)             # ' + vs(SUM) + ' ' + vs(A2) + '\n\ncos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))\nprint(round(cos, 4))            # ' + f(COS, 4)
            }),
            S.text({ key: 'h1n', x: 500, y: 460, anchor: 'top', w: 760, cls: 'wrap center neutraltext', size: 14, text: 'The @ operator means "dot product" for two vectors — and, as the next lesson shows, "matrix multiplication" for grids.' })
          ];
        }
      }
    ],

    summary: [
      'A <b>vector</b> is an ordered list of numbers; its <b>dimension</b> is how many it holds. Words, houses and documents all become vectors.',
      'Vectors add and scale <b>slot by slot</b>. In 2-D, adding is walking tip to tail; scaling stretches or flips the arrow.',
      'Length is <b>|a| = √(a · a)</b> — Pythagoras in any number of dimensions. Dividing by it gives a unit vector.',
      'The <b>dot product</b> multiplies matching slots and adds: [2, 1] · [1, 3] = 2 + 3 = 5. It equals |a| |b| cos θ.',
      'Positive = same general direction, 0 = orthogonal, negative = opposite. <b>Cosine similarity</b> divides out the lengths to compare direction only.',
      'Neurons, attention scores and semantic search are all dot products — done billions of times.'
    ],

    quiz: [
      {
        q: 'What is <code>[3, −1] · [2, 4]</code>?',
        options: ['[6, −4]', '2', '10', '5'],
        answer: 1,
        why: 'Multiply matching slots, then add: 3×2 + (−1)×4 = 6 − 4 = 2. The answer is a single number, not a vector — [6, −4] is the products before the adding step.'
      },
      {
        q: 'Two embeddings have a dot product of exactly 0. What does that tell you?',
        options: ['One of them is the zero vector, always', 'They are at 90° to each other (orthogonal) — no shared direction', 'They are identical', 'They point in opposite directions'],
        answer: 1,
        why: 'a · b = |a| |b| cos θ. For two non-zero vectors this is 0 only when cos θ = 0, i.e. θ = 90°. Opposite directions would give a negative value.'
      },
      {
        q: 'Vector u = [1, 1] and v = [10, 10]. Which statement is true?',
        options: ['Their cosine similarity is 1, even though v is much longer', 'Their cosine similarity is 10', 'Their dot product is 2', 'They cannot be compared because their lengths differ'],
        answer: 0,
        why: 'v is just 10·u, so they point the same way: cos θ = 1. Their raw dot product is 20 — inflated by v\'s length — which is exactly why cosine similarity divides the lengths out.'
      },
      {
        q: 'Why does <code>np.dot([1, 2], [1, 2, 3])</code> fail?',
        options: ['numpy needs floats, not integers', 'The dot product only works in 2-D', 'The vectors have different dimensions, so the 3 has no partner to multiply', 'The second vector is too long to fit in memory'],
        answer: 2,
        why: 'The dot product pairs slot i with slot i. A (2,) and a (3,) vector cannot be paired up, so there is no answer — check your shapes.'
      },
      {
        q: 'What is the length of a = [2, 1], and how is it related to the dot product?',
        options: ['3, the sum of the components', '√5 ≈ 2.236, because |a| = √(a · a) and a · a = 4 + 1 = 5', '5, because a · a = 5', '2, the largest component'],
        answer: 1,
        why: 'Length is √(sum of squares) — Pythagoras. The sum of squares is exactly a · a, so |a| = √(a · a) = √5. The dot product of a with itself is the squared length, not the length.'
      }
    ]
  });
})();
