const $ = (id) => document.getElementById(id);
const EXAMPLES = [
  "What happens if an ATM keeps my money?",
  "গৃহঋণের সর্বোচ্চ মেয়াদ কত বছর?",
  "How much can a woman entrepreneur borrow without collateral?",
  "হারানো কার্ড বদলাতে কত টাকা লাগে?",
];
const skipped = new Set(); // documents the user has unticked
let documents = [];

const count = (number, word) => `${number} ${word}${number === 1 ? "" : "s"}`;

// Every value from a file goes in as text, never as HTML.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

async function call(path, options) {
  const response = await fetch(path, options);
  if (response.ok) return response.status === 204 ? null : response.json();
  const body = await response.json().catch(() => ({}));
  throw new Error(typeof body.detail === "string" ? body.detail : "Something went wrong. Please try again.");
}

async function loadDocuments() {
  documents = await call("api/documents");
  $("documents").replaceChildren(
    ...documents.map((d) => {
      const box = el("input", { type: "checkbox", checked: !skipped.has(d.id) });
      box.onchange = () => (box.checked ? skipped.delete(d.id) : skipped.add(d.id));
      const facts = [count(d.pages, "page")];
      if (d.converted) facts.push("Bijoy text converted");
      if (d.unread_pages) facts.push(`${count(d.unread_pages, "scanned page")} not read`);
      const remove = el("button", { type: "button", textContent: "×", title: `Delete ${d.name}` });
      remove.setAttribute("aria-label", `Delete ${d.name}`);
      remove.onclick = async () => {
        if (!confirm(`Delete ${d.name}?`)) return;
        await call(`api/documents/${d.id}`, { method: "DELETE" });
        await loadDocuments();
      };
      return el("li", {}, el("label", {}, box, ` ${d.name}`, el("small", { textContent: facts.join(" · ") })), remove);
    }),
  );
}

async function upload(files) {
  $("upload-error").textContent = "";
  for (const file of files) {
    $("upload-text").textContent = `Reading ${file.name}…`;
    const body = new FormData();
    body.append("file", file);
    try {
      await call("api/documents", { method: "POST", body });
    } catch (error) {
      $("upload-error").textContent = `${file.name}: ${error.message}`;
    }
  }
  $("upload-text").textContent = "Add PDF files";
  $("file").value = "";
  await loadDocuments();
}

function showPage(source) {
  $("page-title").textContent = `${source.document}, page ${source.page}`;
  $("page").src = `api/documents/${source.document_id}/pages/${source.page}.png`;
  $("page").alt = `Page ${source.page} of ${source.document}`;
  $("page").hidden = false;
  for (const button of document.querySelectorAll(".source")) {
    button.setAttribute("aria-current", String(button.dataset.number === String(source.number)));
  }
}

function withCitations(text, sources) {
  return text.split(/(\[\d+\])/).map((part) => {
    const source = /^\[\d+\]$/.test(part) && sources[Number(part.slice(1, -1)) - 1];
    if (!source) return part;
    const button = el("button", { type: "button", className: "cite", textContent: source.number });
    button.onclick = () => showPage(source);
    return button;
  });
}

function show(answer) {
  if (!answer.found) {
    $("result").replaceChildren(
      el("p", { className: "answer", textContent: "The documents do not seem to answer this." }),
      el("p", { className: "meta", textContent: "Try other words, or add the document that covers it." }),
    );
    $("page").hidden = true;
    $("page-title").textContent = "The cited page appears here.";
    return;
  }
  const seconds = ((answer.timing.search_ms + answer.timing.answer_ms) / 1000).toFixed(1);
  const kind = answer.written_by === "model" ? "Written by the language model" : "Quoted from the document";
  const nodes = [
    el("p", { className: "answer" }, ...withCitations(answer.text, answer.sources)),
    el("p", { className: "meta", textContent: `${kind} · ${seconds} s` }),
  ];
  if (answer.note) nodes.push(el("p", { className: "note", textContent: answer.note }));
  for (const source of answer.sources) {
    const button = el(
      "button",
      { type: "button", className: "source" },
      el("b", { textContent: `${source.number}. ${source.document}, page ${source.page}` }),
      el("span", { textContent: source.text }),
    );
    button.dataset.number = source.number;
    button.onclick = () => showPage(source);
    nodes.push(button);
  }
  $("result").replaceChildren(...nodes);
  showPage(answer.sources[(answer.citations[0] ?? 1) - 1]);
}

async function ask(question) {
  if (question.trim().length < 2) return;
  $("ask").disabled = true;
  $("ask").textContent = "Searching…";
  try {
    const chosen = documents.filter((d) => !skipped.has(d.id)).map((d) => d.id);
    show(
      await call("api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, documents: chosen }),
      }),
    );
  } catch (error) {
    $("result").replaceChildren(el("p", { className: "error", textContent: error.message }));
  } finally {
    $("ask").disabled = false;
    $("ask").textContent = "Ask";
  }
}

$("form").onsubmit = (event) => {
  event.preventDefault();
  ask($("question").value);
};
$("file").onchange = () => upload([...$("file").files]);
$("drop").ondragover = (event) => {
  event.preventDefault();
  $("drop").classList.add("over");
};
$("drop").ondragleave = () => $("drop").classList.remove("over");
$("drop").ondrop = (event) => {
  event.preventDefault();
  $("drop").classList.remove("over");
  upload([...event.dataTransfer.files]);
};
$("examples").append(
  ...EXAMPLES.map((text) => {
    const button = el("button", { type: "button", textContent: text });
    button.onclick = () => {
      $("question").value = text;
      ask(text);
    };
    return button;
  }),
);
loadDocuments();
