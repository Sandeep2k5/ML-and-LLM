# Authoring a lesson

Every lesson is a folder with two files:

```
<section>/<lesson>/
  index.html     copy it verbatim from another lesson, only the <title> changes
  lesson.js      the lesson itself
  lesson.css     optional, only if you need something the primitives cannot do
```

No build step, no modules, no framework. A lesson page must work when you
double-click `index.html` straight off the file system.

`docs/example-lesson/` is a working lesson that exercises every primitive.
Open it, click through it, and read `docs/example-lesson/lesson.js` beside this
document — between them they cover everything.

---

## 1. index.html

Copy this exactly. The only thing you change is the `<title>`.

```html
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Self-Attention</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&amp;family=JetBrains+Mono:wght@400;500;700&amp;display=swap" rel="stylesheet">
<link rel="stylesheet" href="../../assets/css/theme.css">
<script src="../../assets/js/course.js"></script>
<script src="../../assets/js/player.js"></script>
</head>
<body>
<script src="lesson.js"></script>
</body>
</html>
```

If you add a `lesson.css`, link it after `theme.css`.

The player works out the lesson's title, its section, and its previous/next
links from the folder path plus `assets/js/course.js`. You never hard-code
navigation.

---

## 2. The shape of lesson.js

```js
(function () {
  'use strict';

  LV.create({
    glossary: {
      'logit': 'A raw, unnormalised score the model produces for one token...'
    },
    steps: [
      {
        chapter: 'Setup',
        title:   'Three tokens go in',
        text:    '<p>...</p>',
        deeper:  '<p>optional, hidden behind a "Go deeper" toggle</p>',
        code:    'x = tokens[0]',          // optional, shown in the panel
        say:     'optional narration text',
        scene: function (S, ctx) { return [ /* primitives */ ]; },
        onEnter: function (ctx) { /* optional, for interactive steps */ }
      }
    ],
    summary: ['...', '...'],
    quiz: [{ q: '...', options: ['a','b'], answer: 1, why: '...' }]
  });
})();
```

The player appends a final recap step automatically from `summary` and `quiz` —
do not write one yourself.

### Step fields

| field | what it does |
|---|---|
| `chapter` | Groups steps on the progress bar. 4–7 chapters per lesson. |
| `title` | Short, specific. Shown in the panel and as the progress tooltip. |
| `text` | The explanation, as HTML. Required. |
| `deeper` | Optional extra depth behind a collapsed toggle. |
| `code` | Optional code snippet shown under the text, syntax highlighted. |
| `codeTitle`, `codeLang` | Caption and language (`py` default, or `js`). |
| `say` | Narration override. Defaults to title + text with tags stripped. |
| `scene` | `(S, ctx) => [primitives]`. Required. |
| `onEnter` | Runs after the scene is drawn. May return a cleanup function. |

### ctx

| member | what it is |
|---|---|
| `ctx.state` | A plain object that survives between steps. Interactive state lives here. |
| `ctx.refresh()` | Re-runs the current scene (animated) with the current state. |
| `ctx.el(key)` | The DOM element for a key, or null. |
| `ctx.geom(key)` | `{x, y, w, h, cx, cy}` for a key in stage coordinates. |
| `ctx.go(i)` | Jump to step `i` (0-based). |
| `ctx.stage`, `ctx.panel` | The stage and panel elements. |

---

## 3. The stage

The stage is **always 1000 × 600 logical pixels**, scaled to fit whatever space
the browser has. Place everything with exact coordinates and never think about
screen size.

- Keep content inside a **20 px margin** — so x from 20 to 980, y from 20 to 580.
- `x`/`y` are the element's **top-left** unless you set `anchor`.
- `anchor`: `tl` (default), `top`, `tr`, `left`, `center`, `right`, `bl`, `bottom`, `br`.
  `anchor: 'center'` means "x,y is the middle of this thing", which is what you
  want most of the time for anything you are lining up.

### Keys are the whole point

Every primitive needs a unique `key` string.

- **Same key in the next step** → the existing element *transitions* to its new
  position, size, colour and text. This is what makes the diagram move.
- **New key** → it enters (fades and scales in, or flies in from `from`).
- **Key gone** → it fades out and is removed.
- **Same key, different `kind`** → the element is destroyed and rebuilt. Use a
  different key when a thing genuinely becomes a different kind of thing.

Therefore: *keep the keys stable across steps.* If a box called `enc` exists in
steps 4–9, give it key `enc` in all six scenes, even when nothing about it
changes. Re-creating it every step is the single most common way to make a
lesson feel like a slideshow instead of an animation.

A shared helper that returns the same spec object for several steps (see
`GA`/`GB`/`GC` in the example lesson) is a good way to guarantee this.

---

## 4. Props every primitive takes

```
key      required, unique string
x, y     position in stage coordinates
w, h     size. Optional for box/token/text — they size to their content.
         Set them when you want the size to animate or an arrow to aim exactly.
anchor   tl | top | tr | left | center | right | bl | bottom | br
tone     neutral | muted | accent | green | orange | red | purple | yellow | teal | pink
text     plain text. "\n" starts a new line.
html     raw HTML instead of text
size     font size in px (minimum 11; 13+ for anything the learner must read)
mono     monospace
bold, italic
opacity  0..1
z        stacking order
rotate   degrees
scale    multiplier
dim      true = faded back (use for "not what we are looking at right now")
pulse    true = a soft repeating ring, for "look here"
glow     true = a steady halo, for "this is the current thing"
delay    ms — stagger beats inside one step
dur      ms — override this element's transition duration
from     'otherKey' or [x, y] — where this element flies in from
enter    'none' = appear with no entry animation
tip      hover/tap tooltip text
label    caption above (box, token, text, matrix, bars, doc)
sub      caption below
cls      extra CSS class, style: extra inline style
allowOverlap  true = this element is allowed to overlap others (silences the
              overlap warning; use it deliberately, not to silence real problems)
```

---

## 5. Primitives

### S.box
A labelled rectangle. `S.box({key:'enc', x:100, y:200, w:160, h:70, text:'encoder', tone:'purple', label:'stage 1', sub:'12 layers'})`

### S.token
A monospace pill for words, tokens and ids. Sizes itself to its text.

### S.text
Plain text, no border. `\n` works. Without `w` it never wraps; with `w` it wraps
inside that width. Add `cls: 'center'` or `'wrap center neutraltext'` for
centred body copy (`neutraltext` uses the normal foreground colour instead of
the tone colour).

### S.html
Raw HTML — inline SVG, form controls, anything the primitives cannot express.
Give it `w` and `h`. Form controls inside it are already styled.

### S.region
A dashed, titled container. `S.region({key:'r1', x:60, y:120, w:300, h:260, title:'retriever', tone:'teal'})`
Regions never trigger overlap warnings — they are meant to contain things.

### S.arrow
Joins **keys**, not coordinates.

```js
S.arrow({ key:'a1', from:'q', to:'k' })                       // auto sides
S.arrow({ key:'a2', from:'q@right', to:'k@left', gap:10 })    // forced sides
S.arrow({ key:'a3', points:['a@bottom',[500,420],'b@top'] })  // multi-segment
```
Options: `head:false`, `both:true`, `dashed`, `flow` (crawling dashes = data
moving), `width`, `label`, `labelDx`, `labelDy`, `tone`, `gap`.
Sides are `top|bottom|left|right|center`. Segments are keyed `a1#0`, `a1#1`, the
head `a1#head`, the label `a1.label`.

### S.matrix
```js
S.matrix({
  key:'A', x:120, y:200, data:[[1,2,3],[4,5,6]],
  cell:46, cellH:34, gap:4,          // cell size
  tone:'accent', label:'A', showShape:true,   // showShape prints "2 × 3"
  rowLabels:['r0','r1'], colLabels:['c0','c1','c2'],
  digits:2,                          // decimal places
  hl:{rows:[0], tone:'orange'},      // or {cols:[...]} or {cells:[[r,c],...]}
  focus:true,                        // dim everything not highlighted
  heat:true,                         // shade cells by value
  stagger:40,                        // ms between cells appearing
  cellFrom:'work'                    // cells fly in from this key
})
```
- Cells are keyed `A[0][2]` — aim arrows at individual cells.
- `hl` also takes an **array** of highlight objects with different tones.
- `S.matrixGeom(sameProps)` returns `{w, h, x, y, body, cell(r,c), colX(c), rowY(r)}`
  in absolute stage coordinates, so you can place things relative to a matrix.

### S.vector
A 1-D matrix. `values`, plus `vertical:true` for a column. Cells are keyed both
`v[0][2]` and the shorthand `v[2]`.

### S.bars
Bars growing from a baseline — the right way to show a softmax or any
distribution, because the bars visibly rise and fall when the numbers change.
```js
S.bars({ key:'p', x:560, y:150, w:330, h:240, values:[0.61,0.22,0.14,0.03],
         labels:['cat','mat','sun','and'], max:1, tone:'green',
         hl:0, digits:3, label:'probabilities' })
```
Bars are keyed `p.bar[0]`, values `p.val[0]`, labels `p.lbl[0]`.

### S.code
Real code on the stage with line numbers and syntax highlighting.
```js
S.code({ key:'c', x:440, y:130, w:470, h:230, title:'attention.py',
         lang:'py', hl:[4,5], code:'...' })
```
`hl` is 1-based line numbers. Moving the highlight between steps makes it slide
down the listing. `lang` is `py` (default), `js` or `json`.

### S.doc
A file card, so a document can visibly fly into a loader and split into chunks.
```js
S.doc({ key:'f1', x:110, y:160, w:120, h:140, icon:'📄', title:'notes.pdf',
        lines:7, tone:'teal', sub:'1 of 40' })
```
`lines` is either a count (grey rules) or an array of strings (real text).

---

## 6. Colour conventions — the same across all 31 lessons

A learner moving from lesson 3 to lesson 20 must not have to relearn what blue
means. Use these, and colour the matching words in the panel with
`<span class="c-accent">`, `c-green`, `c-orange`, `c-purple`, `c-red`,
`c-teal`, `c-yellow`, `c-pink`, `c-muted`.

| tone | means |
|---|---|
| `accent` (blue) | input, the user's query, the thing entering the system |
| `purple` | model internals: weights, learned parameters, the model itself |
| `green` | results, outputs, correct answers, final probabilities |
| `orange` | the current focus — whatever this step is about right now |
| `red` | errors, masked-out values, things that are blocked or wrong |
| `teal` | retrieved data: documents, chunks, anything from a knowledge store |
| `yellow` | tools, functions and external systems the model calls |
| `neutral` / `muted` | structure, scaffolding, things that are not the point |

Two more rules that matter just as much:

- **Dim, do not delete.** When a step is about row 0 of a matrix, keep the whole
  matrix on the stage and use `focus:true`. Removing the rest makes the learner
  lose their place.
- **One idea per step.** If a step needs two sentences of "and also", it is two
  steps.

---

## 7. Writing the explanation

Every step's `text` must answer three questions, in this order:

1. **What am I looking at?**
2. **What just changed since the last step?**
3. **Why is it done this way?**

Beyond that:

- Define every term the first time it appears. Put it in `glossary` and mark it
  `<span class="term">term</span>` so it gets a tooltip.
- State shapes and dimensions explicitly, every time — `(3, 4) · (4, 2) → (3, 2)`.
- Give the toy example first with real numbers you can check, then say what the
  real scale is (`<div class="note scale">`).
- Where learners get stuck, say so out loud in `<div class="note warn">`.
- Reach back to earlier lessons by name rather than re-teaching them: "this is
  the dot product from lesson 1, done 12 times".

Panel helpers:

```html
<div class="note">...</div>            grey, "Note"
<div class="note warn">...</div>       orange, "Common confusion"
<div class="note analogy">...</div>    teal, "Analogy"
<div class="note scale">...</div>      purple, "In real models"
<div class="note key">...</div>        green, "Key idea"
<div class="formula">softmax(QKᵀ / √d_k) V</div>
<code>inline code</code>
<span class="term" data-tip="...">term</span>
<span class="c-orange">a word coloured like the orange thing on the stage</span>
```

---

## 8. Interactive steps

```js
scene: function (S, ctx) {
  var T = ctx.state.T == null ? 1 : ctx.state.T;
  /* ...compute from T, return primitives... */
},
onEnter: function (ctx) {
  var el = ctx.el('ui');
  var slider = el.querySelector('#t');
  slider.value = String(ctx.state.T == null ? 1 : ctx.state.T);
  function onInput() { ctx.state.T = parseFloat(slider.value); ctx.refresh(); }
  slider.addEventListener('input', onInput);
  return function () { slider.removeEventListener('input', onInput); };
}
```

`ctx.refresh()` tears down `onEnter` (via the cleanup function you returned),
re-renders, and runs `onEnter` again — so `onEnter` must be safe to run many
times.

**Keep the HTML inside the `S.html` element constant while a control is live.**
If the markup string changes, the element is rebuilt and a slider loses its grip
mid-drag. Write the live value into the DOM from `onEnter` instead of
interpolating it into the HTML.

---

## 9. The workflow — write, check, *look*, fix

```bash
node tools/check.mjs 02-llm/05-self-attention      # validate one lesson
node tools/check.mjs                               # validate everything
node tools/shot.mjs 02-llm/05-self-attention 1 7 12 23   # screenshots
node tools/shot.mjs 02-llm/05-self-attention all         # every step
node tools/shot.mjs 02-llm/05-self-attention 7 --dark    # dark theme
node tools/shot.mjs 02-llm/05-self-attention 7 --stage   # stage only
node tools/record.mjs 02-llm/05-self-attention           # video of an autoplay run
```

`check.mjs` renders every step and reports:

**Errors** (must be zero) — a scene that throws, a missing title or text,
duplicate keys, an arrow pointing at a key that does not exist, an `onEnter`
that throws.

**Warnings** (must also be zero) — an element off the 1000 × 600 stage, text
overflowing a box you gave a fixed size to, two elements partially overlapping,
a font below 11 px, a step with no chapter.

`check.mjs` cannot check your arithmetic and cannot tell you whether the lesson
is any good. So:

- **Compute every number with `node` first** and paste the results in, or
  compute them in the lesson itself from the inputs (better — then they cannot
  drift apart).
- **Actually look at the screenshots** with the Read tool. Validation passes on
  plenty of layouts that are ugly, cramped or confusing.

### Before you call a lesson done

- [ ] 25–50 steps, grouped into 4–7 chapters, one idea per step
- [ ] `node tools/check.mjs <dir>` → 0 errors, 0 warnings
- [ ] At least 8 representative steps screenshotted and *looked at*
- [ ] Things visibly move between steps — keys are reused, not recreated
- [ ] Every number is real and verified; every intermediate value is shown
- [ ] Every term defined on first use, with a glossary tooltip
- [ ] At least one analogy, one "common confusion" note, one "in real models" note
- [ ] Shapes stated explicitly wherever a matrix or vector appears
- [ ] Real code (numpy / PyTorch / an SDK) wherever it clarifies
- [ ] 4–6 summary bullets and 4–6 quiz questions that test understanding
- [ ] Read every explanation again as a confused beginner. Anywhere a "but why?"
      could arise, answer it.
