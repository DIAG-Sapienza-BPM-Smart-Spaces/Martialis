import { api, during, getJSON, h, showDocument, stream, toast } from "./lib.js";

const LABEL = { ready: "In the graph", new: "To process", changed: "Changed, to process" };
const size = (n) => (n < 1024 * 1024 ? `${Math.max(1, Math.round(n / 1024))} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`);

export async function render(view, { refresh }) {
  const { formats } = await getJSON("documents");
  const list = h("div", {});
  const progress = h("div", { role: "status" });
  const picker = h("input", { type: "file", multiple: true, accept: formats.join(",") });
  const drop = h("label", { class: "drop" }, picker,
    h("strong", {}, "Drop documents here, or choose them"),
    h("span", {}, "PDF, Word, PowerPoint, text, Markdown, HTML and others, up to 50 MB each"));
  const process = h("button", { class: "primary" }, "Process documents");
  const again = h("button", {}, "Process everything again");

  const load = async () => {
    const { documents } = await getJSON("documents");
    const pending = documents.filter((d) => d.state !== "ready").length;
    process.hidden = !pending;
    process.textContent = pending === 1 ? "Process 1 document" : `Process ${pending} documents`;
    again.hidden = !documents.length;
    list.replaceChildren(documents.length ? table(documents) : h("p", { class: "soft" }, "There are no documents yet."));
  };

  const table = (documents) => h("table", { class: "list" },
    h("thead", {}, h("tr", {}, h("th", {}, "Document"), h("th", {}, "State"),
      h("th", { class: "number optional" }, "Entities"), h("th", { class: "number optional" }, "Relations"),
      h("th", { class: "number optional" }, "Size"), h("th", {}, ""))),
    h("tbody", {}, documents.map((d) => h("tr", {},
      h("td", {}, h("button", { class: "linkish", style: "font-size:1rem", onclick: () => showDocument(d.id) }, d.id)),
      h("td", {}, h("span", { class: `state ${d.state}` }, LABEL[d.state])),
      h("td", { class: "number optional" }, d.state === "new" ? "" : String(d.entities)),
      h("td", { class: "number optional" }, d.state === "new" ? "" : String(d.relations)),
      h("td", { class: "number optional" }, size(d.size)),
      h("td", {}, h("button", { class: "plain", "aria-label": `Delete ${d.id}`, onclick: (e) => remove(e.target, d.id) }, "Delete"))))));

  const remove = (button, id) => {
    // The first click asks, the second one deletes.
    if (!button.dataset.sure) {
      button.dataset.sure = "1";
      button.textContent = "Delete the file?";
      setTimeout(() => { delete button.dataset.sure; button.textContent = "Delete"; }, 4000);
      return;
    }
    during(button, async () => {
      await api(`documents/${id.split("/").map(encodeURIComponent).join("/")}`, { method: "DELETE" });
      await build(false);
    });
  };

  const upload = async (files) => {
    if (!files.length) return;
    const body = new FormData();
    for (const file of files) body.append("files", file);
    try {
      const { saved, refused } = await getJSON("documents", { method: "POST", body });
      for (const r of refused) toast(`${r.name}: ${r.reason}`);
      if (saved.length) toast(saved.length === 1 ? `${saved[0]} added` : `${saved.length} documents added`);
    } catch (error) {
      toast(error.message);
    }
    picker.value = "";
    await load();
    await refresh();
  };

  const build = async (rebuild) => {
    process.disabled = again.disabled = true;
    const bar = h("i", { style: "width:4%" });
    const text = h("p", { class: "small soft" }, "Reading the documents");
    progress.replaceChildren(h("div", { class: "bar" }, bar), text);
    try {
      const report = await stream("build", { rebuild }, (e) => {
        bar.style.width = `${(100 * e.done) / e.total}%`;
        text.textContent = `${e.done} of ${e.total}: ${e.document}`;
      });
      const failed = Object.entries(report.failed);
      progress.replaceChildren(...failed.map(([name, reason]) =>
        h("p", { class: "notice error" }, `${name} was not processed. ${reason}`)));
      if (!failed.length) toast(`The Knowledge Graph has ${report.entities} entities and ${report.relations} relations`);
    } catch (error) {
      progress.replaceChildren(h("p", { class: "notice error" }, error.message));
    } finally {
      process.disabled = again.disabled = false;
      await load();
      await refresh();
    }
  };

  picker.addEventListener("change", () => upload(picker.files));
  for (const type of ["dragenter", "dragover"]) {
    drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.add("over"); });
  }
  for (const type of ["dragleave", "drop"]) {
    drop.addEventListener(type, (e) => { e.preventDefault(); drop.classList.remove("over"); });
  }
  drop.addEventListener("drop", (e) => upload(e.dataTransfer.files));
  process.addEventListener("click", () => build(false));
  again.addEventListener("click", () => build(true));

  view.append(h("div", { class: "page" },
    h("header", {}, h("h1", {}, "Documents"),
      h("p", {}, "The passages go to the search index, the entities and their relations to the Knowledge Graph. Only new and changed documents are processed.")),
    drop, h("div", { class: "row", style: "margin-bottom:18px" }, process, again), progress, list));
  await load();
}
