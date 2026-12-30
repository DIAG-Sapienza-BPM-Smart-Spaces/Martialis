import { getJSON, h, toast } from "./lib.js";
import * as ask from "./ask.js";
import * as documents from "./documents.js";
import * as graph from "./graph.js";
import * as ontology from "./ontology.js";
import * as settings from "./settings.js";

const VIEWS = {
  ask: { title: "Ask", module: ask },
  documents: { title: "Documents", module: documents, count: (s) => s.documents },
  graph: { title: "Knowledge Graph", module: graph, count: (s) => s.entities },
  ontology: { title: "Ontology", module: ontology, count: (s) => s.ontology },
  settings: { title: "Settings", module: settings },
};
const view = document.getElementById("view");
let leave = null;
let run = 0;

/** Read the state of the project and update the side menu. */
export async function refresh() {
  const status = await getJSON("status");
  const current = location.hash.slice(2) || "ask";
  document.getElementById("menu").replaceChildren(
    ...Object.entries(VIEWS).map(([id, { title, count }]) =>
      h("li", {},
        h("a", { href: `#/${id}`, "aria-current": id === current ? "page" : null },
          title, count?.(status) ? h("span", {}, String(count(status))) : null))),
  );
  document.getElementById("project").textContent = status.project;
  document.getElementById("project").title = status.folder;
  document.getElementById("model").textContent =
    status.model === "demo" ? "Demo mode, no language model" : status.model;
  return status;
}

async function show() {
  const id = location.hash.slice(2) || "ask";
  const entry = VIEWS[id] ?? VIEWS.ask;
  const mine = ++run;
  leave?.();
  leave = null;
  document.title = `${entry.title} | Martialis`;
  try {
    const status = await refresh();
    if (mine !== run) return;
    view.replaceChildren();
    leave = (await entry.module.render(view, { status, refresh })) ?? null;
    view.focus({ preventScroll: true });
    if (id !== "ask") scrollTo(0, 0);
  } catch (error) {
    if (mine === run) {
      view.replaceChildren(h("div", { class: "page" }, h("p", { class: "notice error" }, error.message)));
    }
  }
}

addEventListener("hashchange", show);
addEventListener("unhandledrejection", (event) => toast(event.reason?.message ?? "Unexpected error"));
show();
