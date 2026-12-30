import { getJSON, h, showDocument } from "./lib.js";

export async function render(view) {
  const data = await getJSON("graph");
  if (!data.nodes.length) {
    view.append(h("div", { class: "page" }, h("header", {}, h("h1", {}, "Knowledge Graph"),
      h("p", {}, "The graph is empty. It is built when the documents are processed.")),
      h("a", { class: "button primary", href: "#/documents" }, "Go to the documents")));
    return undefined;
  }

  const css = getComputedStyle(document.documentElement);
  const colour = (name) => css.getPropertyValue(name).trim();
  const byId = new Map(data.nodes.map((n) => [n.id, n]));
  const near = new Map(data.nodes.map((n) => [n.id, new Set([n.id])]));
  for (const link of data.links) {
    near.get(link.source).add(link.target);
    near.get(link.target).add(link.source);
  }
  const relations = data.links.map((l) => ({ ...l }));
  const hidden = new Set();
  let selected = null;
  let hovered = null;
  let search = "";

  const canvas = h("div", { class: "canvas" });
  const inspector = h("div", { class: "panel inspector", hidden: true });
  const counts = new Map();
  for (const n of data.nodes) counts.set(n.label, (counts.get(n.label) ?? 0) + 1);

  const query = h("input", { type: "search", placeholder: "Find an entity", "aria-label": "Find an entity" });
  const legend = h("div", { class: "panel legend" }, h("h1", {}, "Knowledge Graph"),
    h("p", { class: "small soft" }, `${data.nodes.length} entities, ${data.links.length} relations`), query,
    h("ul", {}, [...counts].sort((a, b) => b[1] - a[1]).map(([label, count]) => h("li", {},
      h("button", { "aria-pressed": "true", onclick: (e) => {
        const button = e.currentTarget;
        if (hidden.delete(label)) button.setAttribute("aria-pressed", "true");
        else { hidden.add(label); button.setAttribute("aria-pressed", "false"); }
        plot.nodeVisibility(plot.nodeVisibility());
      } }, h("span", { class: "dot", style: `background:${data.colours[label]}` }), label, h("b", {}, String(count)))))),
    h("p", { class: "exports" }, "Export as ",
      [["ttl", "RDF"], ["cypher", "Cypher"], ["json", "JSON"]].map(([f, name]) =>
        h("a", { href: `api/export/${f}`, download: `knowledge-graph.${f}` }, name))));
  view.append(h("div", { class: "graph" }, canvas, legend, inspector));

  const visible = (n) => !hidden.has(n.label);
  const matches = (n) => n.name.toLowerCase().includes(search);
  const focus = () => hovered ?? selected;
  const lit = (n) => (focus() ? near.get(focus().id).has(n.id) : !search || matches(n));
  const end = (x) => (typeof x === "object" ? x : byId.get(x));

  const plot = new ForceGraph(canvas)
    .graphData(data)
    .backgroundColor("rgba(0,0,0,0)")
    .nodeVisibility(visible)
    .linkVisibility((l) => visible(end(l.source)) && visible(end(l.target)))
    .nodeVal((n) => 1.5 + n.degree)
    .linkColor((l) => (!focus() || end(l.source) === focus() || end(l.target) === focus() ? colour("--soft") + "88" : colour("--line")))
    .linkDirectionalArrowLength(3.5)
    .linkDirectionalArrowRelPos(1)
    .linkLabel(() => "")
    .nodeLabel(() => "")
    .nodeCanvasObject((n, ctx, scale) => {
      const radius = 3 + Math.sqrt(n.degree) * 1.9;
      ctx.globalAlpha = lit(n) ? 1 : 0.14;
      ctx.beginPath();
      ctx.arc(n.x, n.y, radius, 0, 2 * Math.PI);
      ctx.fillStyle = data.colours[n.label];
      ctx.fill();
      if (n === selected) {
        ctx.lineWidth = 2 / scale;
        ctx.strokeStyle = colour("--ink");
        ctx.stroke();
      }
      const important = n.degree > 3 || (focus() && lit(n)) || (search && matches(n));
      if (scale > 2 || important) {
        const size = Math.max((n.degree > 3 ? 13 : 11) / scale, 1.6);
        ctx.font = `${n.degree > 3 ? 600 : 450} ${size}px "Schibsted Grotesk", sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        ctx.lineWidth = 3 / scale;
        ctx.strokeStyle = colour("--ground");
        ctx.lineJoin = "round";
        const text = n.name.length > 34 ? `${n.name.slice(0, 33)}…` : n.name;
        ctx.strokeText(text, n.x, n.y + radius + 2 / scale);
        ctx.fillStyle = colour("--ink");
        ctx.fillText(text, n.x, n.y + radius + 2 / scale);
      }
      ctx.globalAlpha = 1;
    })
    .nodePointerAreaPaint((n, paint, ctx) => {
      ctx.fillStyle = paint;
      ctx.beginPath();
      ctx.arc(n.x, n.y, 5 + Math.sqrt(n.degree) * 1.9, 0, 2 * Math.PI);
      ctx.fill();
    })
    .linkCanvasObjectMode(() => "after")
    .linkCanvasObject((l, ctx, scale) => {
      const f = focus();
      if (!f || (l.source !== f && l.target !== f) || scale < 1.2) return;
      ctx.font = `450 ${9.5 / scale}px "Schibsted Grotesk", sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.lineWidth = 3 / scale;
      ctx.strokeStyle = colour("--ground");
      ctx.fillStyle = colour("--soft");
      const x = (l.source.x + l.target.x) / 2;
      const y = (l.source.y + l.target.y) / 2;
      ctx.strokeText(l.type, x, y);
      ctx.fillText(l.type, x, y);
    })
    .onNodeHover((n) => { hovered = n; canvas.style.cursor = n ? "pointer" : ""; })
    .onNodeClick((n) => select(n))
    .onBackgroundClick(() => select(null))
    .autoPauseRedraw(false)
    .warmupTicks(90)
    .cooldownTicks(60);
  plot.d3Force("charge").strength(-150);
  plot.d3Force("link").distance(46);

  const select = (n) => {
    selected = n;
    inspector.hidden = !n;
    if (!n) return;
    const others = relations.filter((r) => r.source === n.id || r.target === n.id);
    inspector.replaceChildren(
      h("div", { class: "row small" }, h("span", { class: "dot", style: `background:${data.colours[n.label]}` }), n.label),
      h("h2", {}, n.name),
      h("dl", { class: "facts" }, Object.entries(n.properties).map(([k, v]) =>
        h("div", {}, h("dt", {}, k.replace(/_/g, " ")), h("dd", {}, Array.isArray(v) ? v.join("; ") : String(v))))),
      h("div", { class: "links" }, others.map((r) => {
        const outgoing = r.source === n.id;
        const other = byId.get(outgoing ? r.target : r.source);
        return h("div", {}, h("small", {}, outgoing ? r.type : `${r.type}, from`),
          h("button", { class: "linkish", onclick: () => { select(other); plot.centerAt(other.x, other.y, 500); } }, other.name));
      })),
      h("p", { class: "exports" }, "From ", n.sources.map((s) =>
        h("button", { class: "linkish", style: "display:block", onclick: () => showDocument(s) }, s))));
  };

  query.addEventListener("input", () => { select(null); search = query.value.trim().toLowerCase(); });
  query.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || !search) return;
    const found = data.nodes.filter((n) => visible(n) && matches(n)).sort((a, b) => b.degree - a.degree)[0];
    if (found) { select(found); plot.centerAt(found.x, found.y, 600).zoom(3, 600); }
  });

  const resize = () => plot.width(canvas.clientWidth).height(canvas.clientHeight);
  resize();
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  setTimeout(() => plot.zoomToFit(400, 70), 250);
  return () => { observer.disconnect(); plot._destructor(); };
}
