// Three slides on the post-viewing interviews, styled after "Pet Vision — SCI 6384 Final.pptx":
// white ground, caps eyebrow in Public Sans, EB Garamond titles, a short black rule over each
// block, greys for body text. Numbers come from data/questionnaire/interview_summary.md.
//
//   NODE_PATH=<dir with pptxgenjs> node scripts/interview_slides.js [out.pptx] [--only N]
//
// --only N writes a deck holding just slide N (used to preview one slide at a time).

const path = require("path");
const pptxgen = require("pptxgenjs");

const SKILL = process.env.PPTX_SKILL || "";
const out = process.argv[2] || path.join(__dirname, "..", "data", "questionnaire", "Pet Vision — interview results.pptx");
const onlyIdx = process.argv.indexOf("--only");
const ONLY = onlyIdx > 0 ? Number(process.argv[onlyIdx + 1]) : 0;

const THEME = {
  name: "Pet Vision",
  headFontFace: "EB Garamond",
  bodyFontFace: "Public Sans",
  colors: {
    dk1: "111111", lt1: "FFFFFF", dk2: "444444", lt2: "E7E7E7",
    accent1: "111111", accent2: "5A5A5A", accent3: "8A8A8A", accent4: "9AA0A6", accent5: "6A6A6A", accent6: "707070",
    hlink: "0563C1", folHlink: "954F72",
  },
};
const INK = "111111", BODY = "444444", SUB = "5A5A5A", MUTE = "8A8A8A", FAINT = "E7E7E7";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in, as the reference deck
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Pet Vision — interview results";
pres.author = "Ruyi Yang, Rain Ma";

const X = 0.89;            // left margin used throughout the reference deck
const W = 13.333 - 2 * X;  // content width
const COL3 = [0.89, 4.83, 8.78], COLW3 = 3.67;

pres.defineSlideMaster({
  title: "PV_CONTENT",
  background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "eyebrow", type: "body", x: X, y: 1.0, w: W, h: 0.3, fontFace: THEME.bodyFontFace, fontSize: 12, bold: true, color: INK, charSpacing: 1, margin: 0, valign: "top", align: "left" }, text: "" } },
    { placeholder: { options: { name: "title", type: "title", x: X, y: 1.42, w: W, h: 0.75, fontFace: THEME.headFontFace, fontSize: 34, color: INK, margin: 0, valign: "top", align: "left" }, text: "" } },
  ],
});

const rule = (s, x, y, w) => s.addShape(pres.shapes.LINE, { x, y, w, h: 0, line: { color: INK, width: 0.75 } });
const meter = (s, x, y, n, of) => {
  for (let i = 0; i < of; i++) {
    s.addShape(pres.shapes.RECTANGLE, { x: x + i * 0.2, y, w: 0.15, h: 0.15, fill: { color: i < n ? INK : FAINT }, line: { type: "none" } });
  }
};
const head = (s, eyebrow, title) => {
  s.addText(eyebrow, { placeholder: "eyebrow" });
  s.addText(title, { placeholder: "title" });
};
const want = (n) => !ONLY || ONLY === n;

// ---- 1. Summary ---------------------------------------------------------
if (want(1)) {
  const s = pres.addSlide({ masterName: "PV_CONTENT" });
  head(s, "POST-VIEWING INTERVIEWS", "From dog height, viewers keep the stops and lose the place");
  s.addText("Six participants watched the dog-height video, then the human-height one, and were interviewed after each.",
    { x: X, y: 2.3, w: W, h: 0.4, fontSize: 15, color: BODY, margin: 0, isTextBox: true });

  const stats = [
    ["6 / 6", "recalled the two long stops: the café patio and the indoor lobby"],
    ["≤ 2 / 6", "at most, for any of the four short passages between them (C–F)"],
    ["4 / 6", "said the dog view hides information: where you are, how big it is, who is there"],
    ["4 of 9", "design votes went to the pet drinking point with a leash post, the clear favourite"],
  ];
  const cw = 2.62, gap = 0.3;
  stats.forEach(([num, label], i) => {
    const x = X + i * (cw + gap);
    rule(s, x, 3.2, cw - 0.2);
    s.addText(num, { x, y: 3.38, w: cw, h: 0.55, fontSize: 28, bold: true, color: INK, margin: 0, isTextBox: true });
    s.addText(label, { x, y: 3.98, w: cw - 0.2, h: 0.9, fontSize: 12, color: SUB, margin: 0, valign: "top", isTextBox: true });
  });

  s.addText("The dog-height view keeps the destinations and drops the context that tells you where you are.",
    { x: X, y: 5.45, w: W, h: 0.5, fontSize: 17, bold: true, color: INK, margin: 0, isTextBox: true });
  s.addText("Recall: free recall after the dog-height video, scored against eight scenes. Votes: multi-select over six designs, nine votes from six people. The researcher’s pilot is excluded.",
    { x: X, y: 6.75, w: W, h: 0.3, fontSize: 11, color: MUTE, margin: 0, isTextBox: true });
  s.addNotes("Six viewers, dog-height video first, human-height second, interviewed after each. Everyone remembered the two long stops, the café patio and the indoor lobby, but the short passages between them were recalled by two people at most. Four of six said the dog view hides where you are. In the design question the pet drinking point with a leash post took four of nine votes.");
}

// ---- 2. Q3 categories ---------------------------------------------------
const CATS = [
  { name: "Information", n: 4, line: "From dog height you lose where you are, how big the space is and who is there." },
  { name: "Shake and comfort", n: 3, line: "The dog-mounted view shakes and makes viewers dizzy; the human view is easier to watch." },
  { name: "Route and movement", n: 2, line: "The dog wanders, and goes where a person on the leash would not." },
  { name: "Attention", n: 1, line: "The dog looks sideways and close, and where it stares is where it goes next." },
  { name: "Scale and the body", n: 1, line: "At dog height, curbs, walls and level changes loom over you." },
  { name: "Study design", n: 1, line: "Once the purpose was clear, the second video was watched more carefully." },
];
if (want(2)) {
  const s = pres.addSlide({ masterName: "PV_CONTENT" });
  head(s, "Q3 · DOG VIEW VS HUMAN VIEW", "Six kinds of difference, led by lost information");
  CATS.forEach((c, i) => {
    const x = COL3[i % 3], y = i < 3 ? 2.5 : 4.5;
    rule(s, x, y, COLW3);
    s.addText(`${i + 1}  ${c.name}`, { x, y: y + 0.18, w: COLW3, h: 0.32, fontSize: 16, bold: true, color: INK, margin: 0, isTextBox: true });
    meter(s, x, y + 0.62, c.n, 6);
    s.addText(`${c.n} of 6`, { x: x + 1.3, y: y + 0.58, w: 1.0, h: 0.22, fontSize: 11, color: MUTE, margin: 0, isTextBox: true });
    s.addText(c.line, { x, y: y + 0.95, w: COLW3, h: 0.95, fontSize: 14, color: BODY, margin: 0, valign: "top", isTextBox: true });
  });
  s.addText("Counted over six participants; each square is one person who raised the point after the second, human-height video.",
    { x: X, y: 6.75, w: W, h: 0.3, fontSize: 11, color: MUTE, margin: 0, isTextBox: true });
  s.addNotes("After the human-height video we asked what differed. The answers fall into six groups. Information leads: four of six said the dog view hides where you are, how big the space is and who is there. Three mentioned the shake, which is partly the harness camera, not height. Route, attention, scale and the order of the two videos each came up once or twice.");
}

// ---- 3. Their points ----------------------------------------------------
const POINTS = [
  { col: 0, cat: "1  Information", items: [
    ["From dog height the café is just tables and chairs; nothing says where you are.", "Chelsea"],
    ["The Starbucks logo and the lobby are only legible from human height.", "Lucas"],
    ["The big sunny lawn only reads as a lawn from human height; the view feels more open.", "Chelsea, Haihang"],
    ["The dog watched one man the whole time, so the talk with the woman opposite is invisible.", "Jonathan"],
  ] },
  { col: 1, cat: "2  Shake and comfort", items: [
    ["The dog view shakes and is dizzying; the human view is steadier and more comfortable.", "Chelsea, Chong, Shawn"],
  ] },
  { col: 1, cat: "3  Route and movement", items: [
    ["The two routes differ slightly but go the same way.", "Haihang"],
    ["The dog wanders; the person on the leash walks straighter.", "Jonathan"],
    ["In crowded rooms the dog weaves between sofas while the person stops.", "Jonathan"],
  ] },
  { col: 2, cat: "4  Attention", items: [
    ["The dog looks sideways and close, not up or ahead.", "Chong"],
    ["When it stares one way for a while, it is about to go there.", "Chong"],
  ] },
  { col: 2, cat: "5  Scale and the body", items: [
    ["Curbs and walls feel like they are “attacking me”.", "Lucas"],
  ] },
  { col: 2, cat: "6  Study design", items: [
    ["Knowing the purpose, the second video was watched more carefully.", "Shawn"],
  ] },
];
if (want(3)) {
  const s = pres.addSlide({ masterName: "PV_CONTENT" });
  head(s, "Q3 · IN THEIR WORDS", "What each viewer pointed to");
  // rough line count per item, so groups in one column stack without overlap
  const CHARS_PER_LINE = 44, LINE = 0.215, PARA = 0.1;
  const yAt = [2.45, 2.45, 2.45];
  for (const g of POINTS) {
    const x = COL3[g.col];
    let y = yAt[g.col];
    rule(s, x, y, COLW3);
    s.addText(g.cat, { x, y: y + 0.14, w: COLW3, h: 0.3, fontSize: 15, bold: true, color: INK, margin: 0, isTextBox: true });
    const runs = [];
    let lines = 0;
    g.items.forEach(([t, who], i) => {
      runs.push({ text: t + " ", options: { color: BODY } });
      runs.push({ text: who, options: { color: MUTE, breakLine: i < g.items.length - 1 } });
      lines += Math.ceil((t.length + who.length + 1) / CHARS_PER_LINE);
    });
    const h = lines * LINE + (g.items.length - 1) * PARA + 0.1;
    s.addText(runs, { x, y: y + 0.5, w: COLW3, h, fontSize: 12.5, margin: 0, valign: "top", paraSpaceAfter: 6, isTextBox: true });
    yAt[g.col] = y + 0.5 + h + 0.3;
  }
  s.addText("Said after the second, human-height video; translated and condensed from the transcripts. Six participants, the researcher’s pilot excluded.",
    { x: X, y: 6.75, w: W, h: 0.3, fontSize: 11, color: MUTE, margin: 0, isTextBox: true });
  s.addNotes("The points behind each group, with who said them. Information carries the most: the café that is only tables and chairs, the logo you only see from human height, the lawn that shrinks, and the conversation the dog never looked at.");
}

(async () => {
  await pres.writeFile({ fileName: out });
  if (SKILL) {
    const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
    await applyTheme(out, THEME);
  }
  console.log(out);
})();
