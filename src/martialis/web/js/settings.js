import { during, getJSON, h, toast } from "./lib.js";

const PROVIDERS = [
  ["openai", "OpenAI"],
  ["openai_compatible", "Another server (Ollama, vLLM, LM Studio)"],
  ["demo", "Demo, only for the examples (no language model)"],
];
const EMBEDDINGS = [
  ["openai", "OpenAI"],
  ["openai_compatible", "The same server as the language model"],
  ["hashing", "Offline, compares spelling only"],
];

export async function render(view, { refresh }) {
  const s = await getJSON("settings");
  const field = (text, control, help) => h("label", {}, h("span", {}, text), control, help ? h("small", {}, help) : null);
  const select = (options, value) => {
    const node = h("select", {}, options.map(([v, text]) => h("option", { value: v }, text)));
    node.value = value;
    return node;
  };
  const input = (value, props = {}) => h("input", { value: value ?? "", ...props });
  const save = async (button, json) => {
    const done = await during(button, () => getJSON("settings", { method: "PUT", json }));
    if (done) { toast("Settings saved"); await refresh(); }
    return done;
  };

  // Domain
  const description = input(s.domain.description);
  const language = input(s.domain.language);
  const instructions = h("textarea", { rows: 4 });
  instructions.value = s.domain.instructions;
  const saveDomain = h("button", { class: "primary" }, "Save domain");
  saveDomain.addEventListener("click", () => save(saveDomain, {
    domain: { description: description.value, language: language.value, instructions: instructions.value } }));

  // Model
  const provider = select(PROVIDERS, s.model.provider);
  const model = input(s.model.model);
  const url = input(s.model.base_url, { placeholder: "http://localhost:11434/v1" });
  const key = input("", { type: "password", autocomplete: "off",
    placeholder: s.model.key_set ? "Already set. Write a new one to replace it" : "" });
  const embeddings = select(EMBEDDINGS, s.model.embedding_provider);
  const embeddingModel = input(s.model.embedding_model);
  const fields = {
    model: field("Model", model),
    url: field("Address of the server", url, "The address of its OpenAI-compatible API, usually ending in /v1."),
    key: field("API key", key, `Saved in the .env file of the project as ${s.model.key_name}. It is never shown again.`),
    embeddingModel: field("Embedding model", embeddingModel),
  };
  const adapt = () => {
    fields.model.hidden = provider.value === "demo";
    fields.url.hidden = provider.value !== "openai_compatible" && embeddings.value !== "openai_compatible";
    fields.key.hidden = provider.value === "demo" && embeddings.value === "hashing";
    fields.embeddingModel.hidden = embeddings.value === "hashing";
  };
  provider.addEventListener("change", () => {
    embeddings.value = provider.value === "demo" ? "hashing" : provider.value;
    adapt();
  });
  embeddings.addEventListener("change", adapt);
  adapt();
  const outcome = h("div", { class: "result" });
  const saveModel = h("button", { class: "primary" }, "Save model");
  const saveModelNow = async () => {
    const done = await save(saveModel, { model: {
      provider: provider.value, model: model.value.trim(), base_url: url.value.trim() || null,
      api_key: key.value.trim() || null, embedding_provider: embeddings.value, embedding_model: embeddingModel.value.trim() } });
    if (done) key.value = "";
    return done;
  };
  saveModel.addEventListener("click", saveModelNow);
  const test = h("button", {}, "Save and test");
  test.addEventListener("click", async () => {
    if (!(await saveModelNow())) return;
    const reply = await during(test, () => getJSON("check", { method: "POST" }));
    if (reply) outcome.replaceChildren(...reply.results.map((r) =>
      h("div", { class: `verdict ${r.ok ? "good" : "warn"}` }, `${r.name}: ${r.message}`)));
  });

  // Validation
  const score = input(s.validation.min_score, { type: "number", min: "0", max: "1", step: "0.05" });
  const revisions = input(s.validation.max_revisions, { type: "number", min: "0", max: "10" });
  const scope = select([["ontology", "The whole ontology, as in the paper"], ["task", "Only what the request needs"]], s.validation.scope);
  const saveValidation = h("button", { class: "primary" }, "Save validation");
  saveValidation.addEventListener("click", () => save(saveValidation, {
    validation: { min_score: Number(score.value), max_revisions: Number(revisions.value), scope: scope.value } }));

  view.append(h("div", { class: "page" },
    h("header", {}, h("h1", {}, "Settings"),
      h("p", {}, "They are saved in martialis.yaml, in the folder of the project. The file has more options than this page.")),
    h("section", {}, h("h2", {}, "Domain"), h("div", { class: "form" },
      field("What the documents are about", description, "For example: commercial contracts, maintenance of industrial machines, building regulations."),
      field("Language of the answers", language),
      field("Rules for the model", instructions, "Optional. For example: always report amounts with their currency."),
      h("div", {}, saveDomain))),
    h("section", {}, h("h2", {}, "Language model"),
      h("div", { class: "form" }, field("Provider", provider,
        "The text of the documents is sent to the provider. With a server on your own computer nothing leaves it."),
        fields.model, field("Embeddings", embeddings, "After changing them, process every document again."), fields.embeddingModel,
        fields.url, fields.key, h("div", { class: "row" }, saveModel, test)), outcome),
    h("section", {}, h("h2", {}, "Validation of the texts"), h("div", { class: "form" },
      field("Minimum score", score, "Below this score a text is revised."),
      field("Maximum number of revisions", revisions), field("What the score is computed on", scope),
      h("div", {}, saveValidation)))));
}
