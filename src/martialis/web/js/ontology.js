import { api, during, getJSON, h, toast } from "./lib.js";
import { missingView, scoreView } from "./ask.js";

export async function render(view, { status, refresh }) {
  const body = h("div", {});
  const picker = h("input", { type: "file" });
  const drop = h("label", { class: "drop" }, picker,
    h("strong", {}, "Add an ontology"), h("span", {}, "OWL, RDFS or SHACL, in Turtle, RDF/XML, N-Triples or JSON-LD"));
  const draft = h("button", {}, "Draft one from the documents");

  const change = async (button, action, message) => {
    const data = await during(button, action);
    if (!data) return;
    toast(message);
    show(data);
    await refresh();
  };
  const upload = (file) => {
    if (!file) return;
    const form = new FormData();
    form.append("file", file);
    change(picker, () => getJSON("ontology", { method: "POST", body: form }), `${file.name} added`);
    picker.value = "";
  };
  picker.addEventListener("change", () => upload(picker.files[0]));
  for (const type of ["dragenter", "dragover"]) drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("over"); });
  for (const type of ["dragleave", "drop"]) drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove("over"); });
  drop.addEventListener("drop", (e) => upload(e.dataTransfer.files[0]));
  draft.addEventListener("click", () => change(draft,
    () => getJSON("ontology/draft", { method: "POST" }), "Draft added. Review it before relying on its scores."));

  const item = (name, comment, detail) => h("li", {}, h("strong", {}, name),
    detail ? h("small", {}, detail) : null, comment ? h("small", {}, comment) : null);
  const show = (o) => {
    const has = o.classes.length > 0;
    draft.hidden = has || !status.entities;
    body.replaceChildren(...(has ? [
      h("section", {}, h("h2", {}, "Files"), h("table", { class: "list" }, h("tbody", {}, o.files.map((name) => h("tr", {},
        h("td", {}, name),
        h("td", {}, h("div", { class: "row", style: "justify-content:flex-end" },
          h("a", { href: `api/ontology/files/${encodeURIComponent(name)}`, download: name }, "Download"),
          h("button", { class: "plain", onclick: (e) => change(e.target,
            () => getJSON(`ontology/files/${encodeURIComponent(name)}`, { method: "DELETE" }), `${name} removed`) }, "Remove")))))))),
      h("section", {}, h("div", { class: "columns" },
        h("div", {}, h("h2", {}, `Classes (${o.classes.length})`), h("ul", { class: "vocabulary" },
          o.classes.map((c) => item(c.name, c.comment, c.parents.length ? `a kind of ${c.parents.join(", ")}` : "")))),
        h("div", {}, h("h2", {}, `Relations (${o.relations.length})`), h("ul", { class: "vocabulary" },
          o.relations.map((r) => item(r.name, r.comment, `from ${r.from.join(" or ") || "any class"} to ${r.to.join(" or ") || "any class"}`)))),
        h("div", {}, h("h2", {}, `Attributes (${o.attributes.length})`), h("ul", { class: "vocabulary" },
          o.attributes.map((a) => item(a.name, a.comment, `of ${a.of.join(" or ") || "any class"}`)))))),
      validator(),
    ] : []));
  };

  view.append(h("div", { class: "page" },
    h("header", {}, h("h1", {}, "Ontology"),
      h("p", {}, "It says what a text of your domain must contain. Martialis uses it to guide the extraction of the graph, to plan the texts it writes and to score them.")),
    drop, h("div", { class: "row" }, draft), body));
  show(await getJSON("ontology"));
}

function validator() {
  const text = h("textarea", { rows: 7, "aria-label": "Text to check", placeholder: "Paste a text, for example one written by a person" });
  const result = h("div", { class: "result" });
  const button = h("button", { class: "primary" }, "Check the text");
  const block = (name, kind, missing) =>
    h("i", { class: `${kind} ${missing ? "missing" : ""}`, title: `${name}: ${missing ? "not found" : "found"}` });
  button.addEventListener("click", () => text.value.trim() && during(button, async () => {
    const v = await (await api("validate", { method: "POST", json: { text: text.value } })).json();
    const found = v.present_classes.length + v.present_properties.length;
    const missing = [...v.missing_classes, ...v.missing_properties];
    result.replaceChildren(...[scoreView(v, block, found, found + missing.length), ...missingView(missing, v)].filter(Boolean));
  }));
  return h("section", {}, h("h2", {}, "Check a text"), h("div", { class: "form" }, text, h("div", {}, button)), result);
}
