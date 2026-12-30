import { download, getJSON, h, mark, markdown, plain, readable, showDocument, stream, toast } from "./lib.js";

// The conversation stays in memory while the page is open.
const turns = [];
let busy = false;

export async function render(view, { status, refresh }) {
  const thread = h("div", { class: "thread" }, turns);
  const input = h("textarea", {
    rows: 1, "aria-label": "Your request",
    placeholder: "Ask a question, or describe a text to write",
  });
  const send = h("button", { class: "primary", type: "submit" }, "Send");
  const choice = (value, text, checked) =>
    h("label", {}, h("input", { type: "radio", name: "task", value, checked }), h("span", {}, text));
  const form = h("form", {},
    input,
    h("div", { class: "row spread" },
      h("div", { class: "choice", role: "radiogroup", "aria-label": "Type of request" },
        choice("", "Automatic", true),
        choice("question_answering", "Answer"),
        choice("text_generation", "Write")),
      send));

  const grow = () => {
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight}px`;
  };
  input.addEventListener("input", grow);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      form.requestSubmit();
    }
  });

  let welcome = null;
  const submit = async (request, task) => {
    if (busy || !request.trim()) return;
    busy = send.disabled = true;
    welcome?.remove();
    const turn = h("article", { class: "turn" }, h("h2", { class: "question" }, request));
    const step = h("span", {}, "Starting");
    const working = h("div", { class: "working", role: "status" }, mark(), step);
    turn.append(working);
    turns.push(turn);
    thread.append(turn);
    turn.scrollIntoView({ behavior: "smooth", block: "start" });
    try {
      const { result } = await stream("ask", { request, task: task || null }, (event) => {
        step.textContent = event.step;
      });
      working.replaceWith(...(result.task === "text_generation" ? written(result) : answered(result)));
    } catch (error) {
      working.replaceWith(h("div", {},
        h("p", { class: "notice error" }, error.message),
        h("button", { onclick: () => { input.value = request; grow(); input.focus(); } }, "Edit the request")));
    } finally {
      busy = send.disabled = false;
      turn.scrollIntoView({ behavior: "smooth", block: "start" });
      refresh().catch(() => {});
    }
  };
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const request = input.value;
    if (busy) return;
    input.value = "";
    grow();
    submit(request, new FormData(form).get("task"));
  });

  const page = h("div", { class: "ask" });
  if (!turns.length) {
    welcome = status.documents ? await start(status, submit) : empty(status);
    page.append(welcome);
  }
  if (status.documents || turns.length) {
    page.append(thread, h("div", { class: "composer" }, form));
  }
  view.append(page);
  if (status.documents) input.focus();
}

function problems(status) {
  return [
    ...status.problems,
    status.outdated ? "The model, the ontology or the domain changed. Process every document again to update the Knowledge Graph." : null,
    status.key_missing ? "No API key is set, so the language model cannot answer." : null,
  ].filter(Boolean).map((text) => h("p", { class: "notice" }, text, " ", h("a", { href: text.includes("Process") ? "#/documents" : "#/settings" }, text.includes("Process") ? "Open the documents" : "Open the settings")));
}

function empty(status) {
  return h("div", { class: "welcome" }, h("div", {},
    problems(status),
    h("h1", {}, "Add the documents you want to work with"),
    h("p", {}, "Martialis reads them, builds a Knowledge Graph and uses both to answer questions and to write texts. Every answer shows the evidence it rests on."),
    h("p", { style: "margin-top:24px" }, h("a", { class: "button primary", href: "#/documents" }, "Add documents"))));
}

/** Suggestions made from the graph itself, so that they fit any domain. */
async function start(status, submit) {
  const suggestions = [];
  let preview = null;
  if (status.entities) {
    const data = await getJSON("graph");
    const { nodes, links } = data;
    preview = h("a", { class: "preview", href: "#/graph", "aria-label": "Open the Knowledge Graph" });
    requestAnimationFrame(() => drawPreview(preview, data));
    const byId = new Map(nodes.map((n) => [n.id, n]));
    const ends = new Set(links.map((l) => byId.get(l.target).label));
    const roots = nodes.filter((n) => !ends.has(n.label));
    const subject = (roots.length ? roots : nodes).reduce((a, b) => (b.degree > a.degree ? b : a));
    const types = [...new Map(links.filter((l) => l.source === subject.id).map((l) => [l.type, l])).values()];
    const property = Object.keys(subject.properties).find((k) => /date|value|time/.test(k)) ?? Object.keys(subject.properties)[0];
    if (property) suggestions.push(`What is the ${plain(property)} of ${subject.name}?`);
    if (types.length) suggestions.push(`List every ${plain(types.at(-1).type)} of ${subject.name}`);
    if (types.length > 3) suggestions.push(`List every ${plain(types.at(-3).type)} of ${subject.name}`);
    if (status.ontology) suggestions.push(`Write a report on ${subject.name}`);
  }
  return h("div", { class: `welcome ${preview ? "with-graph" : ""}` }, h("div", {},
    problems(status),
    h("h1", {}, "What do you want to know?"),
    h("p", {}, status.pending
      ? `${status.pending} documents have not been read yet. They will be processed with your first request.`
      : `${status.documents} documents, ${status.entities} entities and ${status.relations} relations are ready.`),
    status.pending ? h("p", { style: "margin-top:24px" }, h("a", { class: "button primary", href: "#/documents" }, "Process the documents")) : null,
    suggestions.length ? h("div", { class: "suggestions" },
      suggestions.map((text) => h("button", { onclick: () => submit(text, "") }, text))) : null), preview);
}

/** The graph of the project, as a picture that leads to its page. */
function drawPreview(node, data) {
  if (!node.clientWidth) return;
  const canvas = h("div", {});
  node.append(canvas);
  const plot = new ForceGraph(canvas)
    .width(node.clientWidth).height(node.clientHeight)
    .graphData({ nodes: structuredClone(data.nodes), links: structuredClone(data.links) })
    .backgroundColor("rgba(0,0,0,0)")
    .nodeColor((n) => data.colours[n.label])
    .nodeLabel(() => "").nodeVal((n) => 1 + n.degree)
    .linkColor(() => getComputedStyle(document.documentElement).getPropertyValue("--line"))
    .enableNodeDrag(false).enableZoomInteraction(false).enablePanInteraction(false).enablePointerInteraction(false)
    .warmupTicks(120).cooldownTicks(0);
  plot.d3Force("charge").strength(-90);
  setTimeout(() => plot.zoomToFit(0, 60), 60);
}

const sourceLink = (name) => h("button", { class: "linkish", onclick: () => showDocument(name) }, name);

function answered(result) {
  const { evidence, claims } = result;
  const documents = new Set(evidence.passages.map((p) => p.document_id));
  const unsupported = claims.filter((c) => !c.supported).length;
  const verdict = result.verified ? "Every statement is supported"
    : unsupported ? `${unsupported} of ${claims.length} statements could not be verified` : "The answer could not be checked";
  return [
    h("div", { class: "answer" }, markdown(result.text), howFound(result)),
    h("aside", { class: "notes", "aria-label": "Evidence" },
      h("p", { class: `verdict ${result.verified ? "good" : "warn"}` }, verdict),
      claims.map((c) => h("div", { class: `note ${c.supported ? "" : "unsupported"}` },
        h("p", {}, c.claim),
        c.evidence ? h("p", { class: "quote" }, readable(c.evidence)) : null,
        documents.has(c.source) ? sourceLink(c.source) : null))),
  ];
}

function howFound(result) {
  const { evidence, cypher = [], reasoning } = result;
  const section = (title, ...content) => h("div", {}, h("h3", {}, title), ...content);
  return h("details", {}, h("summary", {}, "How it was found"),
    h("div", { class: "trace" },
      reasoning ? section("Reasoning", h("p", {}, reasoning)) : null,
      cypher.map((c) => section("Query on the Knowledge Graph", c.query ? h("pre", {}, c.query) : null,
        h("p", { class: "small soft" }, c.error || `${c.rows.length} rows`))),
      evidence.facts.length ? section(`Facts from the graph (${evidence.facts.length})`, h("pre", { class: "passage" }, evidence.facts.join("\n"))) : null,
      evidence.passages.length ? section("Passages", evidence.passages.map((p) => h("div", {},
        h("pre", { class: "passage" }, p.text), sourceLink(p.document_id)))) : null));
}

function written(result) {
  const v = result.validation;
  const block = (name, kind, missing) =>
    h("i", { class: `${kind} ${missing ? "missing" : ""}`, title: `${name}: ${missing ? "not found" : "found"}` });
  const total = v.present_classes.length + v.missing_classes.length + v.present_properties.length + v.missing_properties.length;
  const found = v.present_classes.length + v.present_properties.length;
  const missing = [...v.missing_classes, ...v.missing_properties];
  return [
    h("div", {},
      markdown(result.text, "sheet"),
      h("div", { class: "row tools" },
        h("button", { onclick: async () => { await navigator.clipboard.writeText(result.text); toast("Text copied"); } }, "Copy"),
        h("button", { onclick: () => download("martialis-text.md", result.text) }, "Download")),
      howFound(result)),
    h("aside", { class: "notes", "aria-label": "Validation" },
      scoreView(v, block, found, total),
      result.scores.length > 1 ? h("div", { class: "side-section" }, h("h3", {}, "Versions"),
        h("p", {}, result.scores.map((s) => s.toFixed(2)).join(", then "))) : null,
      missingView(missing, v)),
  ];
}

export function scoreView(v, block, found, total) {
  return h("div", {},
    h("p", { class: "score" }, v.score.toFixed(2)),
    h("div", { class: "blocks", role: "img", "aria-label": `${found} of ${total} elements of the ontology found` },
      v.present_classes.map((n) => block(n, "class", false)), v.missing_classes.map((n) => block(n, "class", true)),
      v.present_properties.map((n) => block(n, "attribute", false)), v.missing_properties.map((n) => block(n, "attribute", true))),
    h("p", { class: "small soft" }, `${found} of ${total} elements of the ontology are in the text. Squares are classes, circles are properties. The score measures completeness, not truth.`));
}

export function missingView(missing, v) {
  return [
    missing.length ? h("div", { class: "side-section" }, h("h3", {}, "Not in the text"),
      missing.map((n) => h("span", { class: "tag" }, plain(n)))) : null,
    v.shacl_conforms !== null ? h("div", { class: "side-section" }, h("h3", {}, "Constraints"),
      v.shacl_conforms ? h("p", {}, "All satisfied") : v.shacl_violations.map((t) => h("div", { class: "note unsupported" }, h("p", {}, t)))) : null,
  ];
}
