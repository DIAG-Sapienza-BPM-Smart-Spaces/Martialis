// Small helpers shared by the views.
import { marked } from "../vendor/marked.esm.js";
import DOMPurify from "../vendor/purify.esm.js";

/** Create an element. Text is always inserted as text, never as HTML. */
export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "class") node.className = value;
    else if (key === "style") node.style.cssText = value;
    else if (key in node && typeof value !== "string") node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat(3).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

/** Render Markdown written by a model. The HTML is sanitised and remote content is removed. */
export function markdown(text, className = "") {
  const node = h("div", { class: `prose ${className}` });
  const html = marked.parse(text, { breaks: true });
  node.innerHTML = DOMPurify.sanitize(html, { FORBID_TAGS: ["img", "style", "form", "input"] });
  return node;
}

export async function api(path, { method = "GET", json, body } = {}) {
  const headers = { "X-Martialis": "1" };
  if (json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  }
  let response;
  try {
    response = await fetch(`api/${path}`, { method, headers, body });
  } catch {
    throw new Error("Martialis is not answering. Check that it is still running in the terminal.");
  }
  if (!response.ok) {
    const detail = (await response.json().catch(() => ({}))).detail;
    throw new Error(typeof detail === "string" ? detail : `The request failed (${response.status})`);
  }
  return response;
}

export const getJSON = async (path, options) => (await api(path, options)).json();

/** Read a stream of JSON lines. Returns the event of type "result". */
export async function stream(path, json, onEvent) {
  const reader = (await api(path, { method: "POST", json })).body
    .pipeThrough(new TextDecoderStream())
    .getReader();
  let buffer = "";
  let result = null;
  for (;;) {
    const { value, done } = await reader.read();
    buffer += value ?? "";
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines.filter(Boolean)) {
      const event = JSON.parse(line);
      if (event.type === "error") throw new Error(event.message);
      if (event.type === "result") result = event;
      else onEvent(event);
    }
    if (done) break;
  }
  if (!result) throw new Error("The connection was interrupted before the end");
  return result;
}

export function toast(message) {
  const node = h("div", { class: "toast" }, message);
  document.getElementById("toasts").replaceChildren(node);
  setTimeout(() => node.remove(), 6000);
}

/** Run an action of a button: the button is disabled meanwhile and errors are shown. */
export async function during(button, action) {
  button.disabled = true;
  try {
    return await action();
  } catch (error) {
    toast(error.message);
    return undefined;
  } finally {
    button.disabled = false;
  }
}

const SVG = "http://www.w3.org/2000/svg";
export function mark() {
  const svg = document.createElementNS(SVG, "svg");
  svg.setAttribute("viewBox", "0 0 64 64");
  svg.setAttribute("class", "mark");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(SVG, "path");
  path.setAttribute("d", "M11 51V15l21 23 21-23v36");
  svg.append(path);
  for (const [x, y] of [[11, 51], [11, 14], [32, 38], [53, 14], [53, 51]]) {
    const circle = document.createElementNS(SVG, "circle");
    circle.setAttribute("cx", x);
    circle.setAttribute("cy", y);
    circle.setAttribute("r", 6.5);
    svg.append(circle);
  }
  return svg;
}

/** Write a triple of the graph as a phrase. Anything else is returned as it is. */
export function readable(evidence) {
  const node = String.raw`\((\w+): (.+?)(?: \{(.*)\})?\)`;
  const edge = evidence.match(new RegExp(`^${node} -\\[(\\w+)[^\\]]*\\]-> ${node}$`));
  if (edge) return `${edge[2]}, ${plain(edge[4])}: ${edge[6]}${edge[7] ? ` (${edge[7].replace(/_/g, " ")})` : ""}`;
  const attribute = evidence.match(new RegExp(`^${node} has (\\w+) = (.*)$`));
  return attribute ? `${attribute[2]}, ${plain(attribute[4])}: ${attribute[5]}` : evidence;
}

export const plain = (name) => {
  const text = name.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/_/g, " ").toLowerCase();
  return text.replace(/^has /, "");
};

export async function showDocument(id) {
  try {
    const { text } = await getJSON(`documents/${id.split("/").map(encodeURIComponent).join("/")}`);
    const dialog = h("dialog", { onclose: () => dialog.remove() });
    dialog.append(
      h("header", {}, h("h2", {}, id), h("button", { onclick: () => dialog.close() }, "Close")),
      h("pre", {}, text),
    );
    document.body.append(dialog);
    dialog.showModal();
  } catch (error) {
    toast(error.message);
  }
}

export function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/markdown" }));
  h("a", { href: url, download: name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
