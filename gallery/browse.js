const $ = (s) => document.querySelector(s);
const esc = (v) =>
  String(v ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
const mutations = {
  none: "Оригинал",
  similar: "Похожий символ",
  sign: "Смена знака",
  remove: "Удаление",
  flip: "Индекс ↔ степень",
  attach: "Смена основания",
  inline: "Перенос на строку",
  random: "Случайная замена",
};
const outcomes = {
  TP: "Принято · верно",
  TN: "Не принято · верно",
  FP: "Принято · ошибка",
  FN: "Не принято · ошибка",
};
function expected(r) {
  return r.positive ? "нужно принять" : "не нужно принимать";
}
let selected = null,
  focus = null,
  mode = "pairs",
  offset = 0,
  requested = null;
function showFormula(row) {
  if (row.id !== requested) return;
  selected = row;
  focus = mode === "glyph" ? (pairList(row.matching)[0]?.i ?? null) : null;
  detail(row);
}
function loadRow(row) {
  requested = row.id;
  document
    .querySelectorAll(".entry")
    .forEach((x) => x.classList.toggle("active", x.dataset.id === row.id));
  history.replaceState(null, "", "#" + encodeURIComponent(row.id));
  const script = document.createElement("script");
  script.src = folder + "/" + encodeURIComponent(row.id) + ".js";
  script.onerror = () => {
    if (row.id === requested)
      $("#main").textContent = "Нет файла с данными этой формулы.";
  };
  script.onload = () => script.remove();
  document.body.append(script);
}
function matches(r) {
  const m = r.matching,
    a = m.assessment;
  const tests = {
    accepted: m.final_accepted,
    review: !m.final_accepted,
    rescued: m.retry && m.final_accepted,
    veto: m.retry?.vetoes.length,
    graph: !m.success,
    glyph: m.success && a.visual_similarity < 0.88,
    structure: m.success && a.structural_similarity < 0.88,
    shape: m.shape_changed_sources.length,
  };
  return !$("#status").value || tests[$("#status").value];
}
const fields = {
  dataset: "set",
  band: "band",
  mutation: "mutation",
  outcome: "case",
};
function list(initial = false) {
  const q = $("#search").value.toLowerCase().trim();
  const rows = DATA.filter(
    (r) =>
      matches(r) &&
      Object.entries(fields).every(
        ([k, f]) => !$("#" + k).value || $("#" + k).value === r[f],
      ) &&
      [r.id, r.original_id, r.latex, r.reference]
        .join(" ")
        .toLowerCase()
        .includes(q),
  );
  const first = initial
    ? Math.max(
        0,
        rows.findIndex(
          (r) => r.id === decodeURIComponent(location.hash.slice(1)),
        ),
      )
    : offset;
  offset = Math.floor(first / 30) * 30;
  $("#prev").disabled = !offset;
  $("#next").disabled = offset + 30 >= rows.length;
  $("#count").textContent = rows.length
    ? `${offset + 1}–${Math.min(rows.length, offset + 30)} из ${rows.length}`
    : "Нет совпадений";
  $("#list").innerHTML = rows
    .slice(offset, offset + 30)
    .map(
      (r) =>
        `<button class="entry" data-id="${esc(r.id)}"><span class="bar"><b>${esc(r.id)}</b><small>${esc(r.set)}</small></span><img loading="lazy" alt="" src="${esc(r.source_image)}"><small class="${r.case[0] === "T" ? "ok" : "bad"}">${outcomes[r.case]}</small></button>`,
    )
    .join("");
  if (!rows.length) {
    requested = selected = null;
    $("#main").textContent = "Нет формул. Измените условия поиска.";
    return;
  }
  $("#list").scrollTop = 0;
  loadRow(rows[first]);
  if (initial && first) $(".entry.active").scrollIntoView({ block: "nearest" });
}
$("#list").onclick = (e) => {
  const b = e.target.closest(".entry");
  if (b) loadRow(DATA.find((r) => r.id === b.dataset.id));
};
$("#prev").onclick = () => {
  offset -= 30;
  list();
};
$("#next").onclick = () => {
  offset += 30;
  list();
};
for (const [id, key] of Object.entries(fields)) {
  if (id === "outcome") {
    for (const [code, label] of Object.entries(outcomes))
      $("#outcome").add(new Option(label, code));
    continue;
  }
  for (const value of [...new Set(DATA.map((r) => r[key]))].sort())
    $("#" + id).add(new Option(mutations[value] || value, value));
}
$("aside").oninput = () => {
  offset = 0;
  list();
};
$('nav a[href="' + folder.replace(/_data$/, "") + '.html"]')?.classList.add(
  "active",
);
const accepted = DATA.filter((r) => r.matching.final_accepted).length;
const errors = DATA.filter((r) => r.case.startsWith("F")).length;
$("#overview").textContent =
  `Всего ${DATA.length} · Принято ${accepted} · Не принято ${DATA.length - accepted} · Ошибок ${errors}`;
queueMicrotask(() => list(true));
