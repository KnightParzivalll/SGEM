const reasons = {
  inversion: "Индекс ↔ степень",
  baseline: "Смещение относительно строки",
  order: "Порядок компонент",
  column: "Выравнивание столбцов",
  cell: "Интервал между ячейками",
  angle: "Угол между компонентами",
};
const limits = {
  mask_drift: "изменение площади",
  lost_ink: "исчезла компонента",
  horizontal_stroke: "форма линии",
  aspect_ratio: "пропорции",
  dot: "форма точки",
  comma: "форма запятой",
  round_ambiguity: "неоднозначный O",
  joint_ambiguity: "возможна j",
  shape_similarity: "сходство масок",
  visual: "визуальный балл ниже 90",
  weak_pair: "минимум ниже 85",
};
const methods = {
  seg: "сегментация",
  scale: "масштаб",
  joint: "штрих и точка",
  blur: "сглаживание",
};
const tabs = {
  pairs: "Совмещение",
  mask: "Компоненты",
  graph: "Графы",
  glyph: "Пары и кандидаты",
  data: "Разметка",
};
const fmt = (x) => (x == null ? "—" : (100 * x).toFixed(1).replace(".", ","));
const color = (x) => (x == null ? "muted" : x >= 0.88 ? "ok" : "bad");
function scores(m) {
  const a = m.assessment;
  return [
    ["Визуальное", a.visual_similarity],
    ["Структурное", a.structural_similarity],
    ["Итоговое", a.similarity],
  ]
    .map(
      ([label, x]) =>
        `<div class="score ${color(x)}"><small>${label}</small><br><b>${fmt(x)}</b><div class="track"><i style="width:${100 * x}%"></i></div></div>`,
    )
    .join("");
}
function explanation(m) {
  const a = m.assessment,
    t = m.retry,
    s = m.structure;
  const why = [];
  if (!m.success)
    why.push(
      !m.coverage_complete
        ? "Неполное покрытие графов"
        : "Недостаточно сохранённых связей",
    );
  if (a.visual_similarity != null && a.visual_similarity < 0.88)
    why.push("Слабое визуальное сходство");
  if (a.structural_similarity != null && a.structural_similarity < 0.88)
    why.push(reasons[s.reason] || "Изменилась структура");
  if (m.final_status === "review_glyph" && !why.length)
    why.push("Проверьте вырезки");
  if (m.row_fallback) why.push("Общее назначение без разбиения на строки");
  const text = why.length ? why.join(" · ") : "Все проверки пройдены";
  if (!t) return esc(text);
  const p = t.proposed;
  return `${esc(text)}<details class="retry"><summary>Повторное сопоставление · ${methods[p.name] || esc(p.name)} · ${t.vetoes.length ? "результат отклонён" : "принято после повтора"}</summary>Исходная оценка ${fmt(t.initial_score)} · После повтора — визуальное сходство ${fmt(p.visual)}, структурное сходство ${fmt(p.structure)}, минимальная оценка пары ${fmt(p.weak)}. ${t.vetoes.map((k) => limits[k] || esc(k)).join(", ")}</details>`;
}
function pairList(m) {
  return m.pairs
    .map((p, i) => ({
      p,
      i,
      value: m.msn.pairs.find((q) => q.source_id === p.source_id)?.score,
    }))
    .sort((a, b) => (a.value ?? 1) - (b.value ?? 1));
}
function crops(r, p) {
  return ["source", "render"]
    .map(
      (s) =>
        `<img class="crop" alt="№ ${p[s + "_id"]}" src="${r[s + "_component_images"][p[s + "_id"]]}">`,
    )
    .join(" → ");
}
function selector(r) {
  const pairs = pairList(r.matching);
  return `<div class="pairs">${pairs.map(({ p, i, value }) => `<button class="pair ${focus === i ? "active" : ""}" data-pair="${i}">${crops(r, p)}<span class="${color(value)}">${p.source_id} → ${p.render_id}<br>${fmt(value)}</span></button>`).join("")}</div>`;
}
function alternatives(r) {
  const m = r.matching,
    p = m.pairs[focus];
  if (!p) return "<p>Выберите пару для сравнения кандидатов.</p>";
  const opts = r.candidate_options.find((o) => o.source_id === p.source_id);
  const prev = m.baseline_pairs.find((o) => o.source_id === p.source_id);
  const q = m.msn.pairs.find((o) => o.source_id === p.source_id);
  return `<h2>Компонент ${p.source_id} → ${p.render_id} · SGEM-MSN ${fmt(q?.score)}</h2>
 <p>${prev ? "До визуальной поправки выбран № " + prev.render_id + ". " : ""}Чем меньше стоимость, тем ближе геометрия. Показаны альтернативы для исходных вырезок. После повторного сопоставления оценки могут отличаться.</p>
 <table><tr><th>Рендер</th><th>Стоимость</th><th>Сеть</th><th>Выбор</th></tr>${(opts?.candidates || []).map((c) => `<tr><td><img class="crop" src="${r.render_component_images[c.render_id]}" alt=""> № ${c.render_id}</td><td>${c.cost}</td><td>${fmt(c.glyph_score)}</td><td class="ok">${c.selected ? "✓" : " "}</td></tr>`).join("")}</table>`;
}
function latexDiff(reference, candidate) {
  const tokens = (text) => [...text.matchAll(/\\[a-zA-Z]+|\\.|\S/gu)];
  const a = tokens(reference);
  const b = tokens(candidate);
  const same = (i, j) => a[i][0] === b[j][0];
  let start = 0, endA = a.length, endB = b.length;
  while (start < endA && start < endB && same(start, start)) start++;
  while (endA > start && endB > start && same(endA - 1, endB - 1)) {
    endA--;
    endB--;
  }

  // Ищем общую подпоследовательность только между первой и последней правками.
  const lengths = Array.from({ length: endA - start + 1 },
    () => new Uint32Array(endB - start + 1));
  for (let i = endA - 1; i >= start; i--) {
    const row = lengths[i - start], next = lengths[i - start + 1];
    for (let j = endB - 1; j >= start; j--) {
      const k = j - start;
      row[k] = same(i, j) ? next[k + 1] + 1 : Math.max(next[k], row[k + 1]);
    }
  }

  const before = [], after = [];
  let i = start, j = start;
  while (i < endA || j < endB) {
    if (i < endA && j < endB && same(i, j)) {
      i++;
      j++;
      continue;
    }
    const fromA = i, fromB = j;
    while (i < endA || j < endB) {
      if (i < endA && j < endB && same(i, j)) break;
      if (j === endB || (i < endA &&
          lengths[i - start + 1][j - start] >= lengths[i - start][j - start + 1])) {
        i++;
      } else {
        j++;
      }
    }
    before.push([fromA, i]);
    after.push([fromB, j]);
  }

  function highlight(text, parts, ranges, kind) {
    let html = "", cursor = 0;
    for (const [first, last] of ranges) {
      const left = parts[first]?.index ?? text.length;
      const right = first === last ? left : parts[last - 1].index + parts[last - 1][0].length;
      html += esc(text.slice(cursor, left));
      if (first === last) {
        const label = kind === "removed" ? "Место вставки" : "Место удаления";
        html += `<span class="diff-gap" role="img" aria-label="${label}" title="${label}"></span>`;
      } else {
        html += `<mark class="${kind}">${esc(text.slice(left, right))}</mark>`;
      }
      cursor = right;
    }
    return html + esc(text.slice(cursor));
  }

  return {
    reference: highlight(reference, a, before, "removed"),
    candidate: highlight(candidate, b, after, "added"),
    changed: before.length > 0,
  };
}

function annotation(r) {
  const diff = latexDiff(r.reference, r.latex);
  const origin = r.set === "SYN"
    ? "Исходная формула из синтетического шаблона."
    : "Исходная аннотация изображения из UniMER-Test. В ней возможны ошибки.";
  const edit = r.positive
    ? "Кандидат совпадает с эталоном. Искусственных изменений нет."
    : `В эталон внесли изменение для проверки SGEM. Тип изменения — ${esc(mutations[r.mutation]?.toLowerCase() || r.mutation)}.`;
  const control = r.control_assessment;
  return `<h2>${outcomes[r.case]}</h2>
    <p>По разметке ${expected(r)}. ${edit}</p>
    ${diff.changed ? `<div class="diff-key">
      <mark class="removed">Было в эталоне</mark>
      <mark class="added">Стало в кандидате</mark>
      <span><span class="diff-gap"></span> Место вставки или удаления</span>
    </div>` : ""}
    <section class="annotation">
      <strong>Кандидат · проверяемый LaTeX</strong>
      <p>SGEM сравнивает рендер этого выражения с исходным изображением.</p>
      <code>${diff.candidate}</code>
    </section>
    <section class="annotation">
      <strong>Эталон · исходный LaTeX из набора</strong>
      <p>${origin} SGEM не использует эталон при оценке кандидата.</p>
      <code>${diff.reference}</code>
    </section>
    ${r.control_image && control ? `<section class="annotation">
      <strong>Контрольная проверка эталона</strong>
      <p>Отдельно проверяем, принимает ли SGEM исходную формулу без внесённой ошибки.</p>
      <div class="original"><img src="${r.control_image}" alt="Рендер эталона"></div>
      <b>${control.accepted ? "Принято" : "Не принято"} · итоговое сходство ${fmt(control.similarity)}</b>
    </section>` : ""}
    <p>Исходник ${esc(r.original_id || r.id)} · медианная высота компонентов ${r.median_px} px</p>`;
}
function section() {
  const r = selected,
    m = r.matching,
    s = m.structure;
  if (mode === "data") return annotation(r);
  if (mode === "glyph")
    return `<p>Пары от слабых к сильным. Среднее ${fmt(m.assessment.mean)} · минимум ${fmt(m.assessment.minimum)}. Визуальный балл = 80% среднего + 20% минимума.</p>${selector(r)}<div id="alternatives">${alternatives(r)}</div>`;
  const info =
    mode === "graph"
      ? `Сохранено связей ${m.relations_preserved} / ${m.relations_checked} · <span style="color:#197477">слева</span> · <span style="color:#3d64b0">выше</span> · <span style="color:#9055ab">степень</span> · <span style="color:#b65424">индекс</span>`
      : mode === "mask"
        ? "Маски после обработки · выберите компонент"
        : "Назначено пар " + m.pairs.length + " · выберите компонент или пару";
  return `<div class="bar"><strong>${info}</strong><div><label><input id="numbers" type="checkbox" style="width:auto"> Номера</label> ${mode === "graph" ? '<label><input id="dense" type="checkbox" style="width:auto"> Все связи</label>' : ""} <button id="clear">Сброс</button> <button id="svg">↓ SVG</button></div></div>
 <div class="scroll" id="drawing"></div>
 <div class="bar"><span id="selection"></span><label>Масштаб <output id="zoomValue" for="zoom"></output> <input style="width:110px" id="zoom" type="range" min="20" max="450" value="50"></label></div>
 ${s?.indices?.length ? `<p>Наибольшее отклонение · ${reasons[s.reason] || esc(s.reason)} ${s.indices.map((i) => `<button data-pair="${i}">${m.pairs[i].source_id} → ${m.pairs[i].render_id}</button>`).join(" ")}</p>` : ""}
 ${selector(r)}`;
}
function applyZoom() {
  const width = $("#zoom").value + "%";
  $("#drawing svg").style.width = width;
  $("#zoomValue").value = width;
}
function draw() {
  if (!$("#drawing")) return;
  $("#drawing").innerHTML = figure(selected, mode, focus);
  applyZoom();
  const p = selected.matching.pairs[focus];
  $("#selection").textContent = p
    ? "Пара " +
      p.source_id +
      " → " +
      p.render_id +
      " · оценка " +
      fmt(
        selected.matching.msn.pairs.find((q) => q.source_id === p.source_id)
          ?.score,
      )
    : focus
      ? "Без пары · № " + focus.id
      : "Все компоненты";
}
function renderTab() {
  document
    .querySelectorAll("[data-tab]")
    .forEach((x) => x.classList.toggle("active", x.dataset.tab === mode));
  $("#section").innerHTML = section();
  if ($("#drawing")) {
    $("#numbers").onchange = draw;
    if ($("#dense")) $("#dense").onchange = draw;
    const width = $("#drawing").clientWidth;
    const initialWidth = Math.min(width, Math.max(460, width / 2));
    $("#zoom").value = Math.round((100 * initialWidth) / width);
    $("#zoom").oninput = applyZoom;
    $("#svg").onclick = downloadFigure;
    $("#clear").onclick = () => choose(null);
    draw();
  }
}
function choose(next) {
  focus = next;
  if (mode === "glyph") $("#alternatives").innerHTML = alternatives(selected);
  else draw();
  document
    .querySelectorAll(".pair")
    .forEach((x) => x.classList.toggle("active", +x.dataset.pair === focus));
}
function detail(r) {
  const m = r.matching;
  $("#main").innerHTML =
    `<article>
 <div class="bar">
   <div>
     <small>${esc(r.set)} · ${esc(mutations[r.mutation] || r.mutation)}</small>
     <h1>${esc(r.id)}</h1>
   </div>
   <div class="decision">
     <span class="badge ${r.case.startsWith("T") ? "ok" : "bad"}">${outcomes[r.case]}</span>
     <small>По разметке ${expected(r)}</small>
   </div>
 </div>
 <div class="panel original two"><div><small>Исходное изображение</small><img alt="Исходник" src="${r.source_image}"></div><div><small>Рендер кандидата</small><img alt="Кандидат" src="${r.render_image}"></div></div>
 <div class="scores">${scores(m)}</div>
 <p>${explanation(m)}</p><small>«Не принято» означает, что нужна ручная проверка. Порог 88 из 100 · итог равен меньшей оценке. Прочерк означает, что проверка пропущена.</small>
 <div class="tabs">${Object.entries(tabs)
   .map(([k, v]) => `<button data-tab="${k}">${v}</button>`)
   .join("")}</div><div class="panel" id="section"></div></article>`;
  renderTab();
  $("#main").scrollTop = 0;
}
$("#main").onclick = (e) => {
  const b = e.target.closest("[data-tab],[data-pair],[data-side]");
  if (!b) return;
  if (b.dataset.tab) {
    mode = b.dataset.tab;
    if (mode === "glyph" && typeof focus !== "number")
      focus = pairList(selected.matching)[0]?.i ?? null;
    renderTab();
  } else if (b.dataset.pair != null) choose(+b.dataset.pair);
  else {
    const side = b.dataset.side,
      id = +b.dataset.id;
    const i = selected.matching.pairs.findIndex((p) => p[side + "_id"] === id);
    choose(i < 0 ? { side, id } : i);
  }
};
