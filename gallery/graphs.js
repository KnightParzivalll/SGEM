// Обе панели сохраняют пропорции своего растра. Рёбра строятся по центрам компонент.
function figure(r, mode, focus) {
  const m = r.matching,
    sides = ["source", "render"],
    graphs = sides.map((s) => r[s + "_graph"]);
  const width = Math.max(
    960,
    Math.min(4600, Math.max(...graphs.map((g) => g.components.length)) * 38),
  );
  const scale = graphs.map(({ image_shape: [h, w] }) =>
    Math.min((width - 80) / w, 360 / h),
  );
  const heights = graphs.map((g, i) =>
    Math.max(108, g.image_shape[0] * scale[i]),
  );
  const gap = mode === "pairs" ? 116 : 64,
    top = [60, 60 + heights[0] + gap],
    height = top[1] + heights[1] + 62;
  const pair = typeof focus === "number" ? m.pairs[focus] : null;
  const pos = graphs.map((g, i) => {
    const [h, w] = g.image_shape,
      k = scale[i],
      x = (width - w * k) / 2,
      y = top[i] + (heights[i] - h * k) / 2;
    const nodes = new Map(
      g.components.map((c) => [
        c.id,
        { x: x + c.centroid[0] * k, y: y + c.centroid[1] * k },
      ]),
    );
    return { x, y, w: w * k, h: h * k, k, nodes };
  });
  const colors = {
    left_of: "#197477",
    above: "#3d64b0",
    upper_right: "#9055ab",
    lower_right: "#b65424",
  };
  const layers = [],
    overlay = [];
  for (const [i, side] of sides.entries()) {
    const g = graphs[i],
      box = pos[i],
      { x, y, w, h, k, nodes } = box;
    const title = i ? "Рендер кандидата" : "Исходное изображение";
    layers.push(
      `<text x="24" y="${top[i] - 24}" font-weight="bold">${title}   ·   ${g.components.length}</text>`,
    );
    const src = r[side + (mode === "mask" ? "_mask_image" : "_image")];
    layers.push(
      `<image href="${src}" x="${x}" y="${y}" width="${w}" height="${h}" opacity="${mode === "graph" ? 0.16 : 1}"/>`,
    );
    const active =
      pair?.[side + "_id"] ?? (focus?.side === side ? focus.id : null);
    if (mode === "graph") {
      const edges = $("#dense")?.checked
        ? g.relationships
        : g.sparse_relationships;
      for (const e of edges) {
        const a = nodes.get(e.from),
          b = nodes.get(e.to);
        if (!a || !b) continue;
        const hot = active === e.from || active === e.to,
          t = colors[e.type] ? e.type : "other";
        const d = Math.hypot(a.x - b.x, a.y - b.y) || 1,
          f = Math.min(0.38, 10 / d);
        layers.push(
          `<line x1="${a.x}" y1="${a.y}" x2="${b.x + (a.x - b.x) * f}" y2="${b.y + (a.y - b.y) * f}" stroke="${colors[t] || "#63778c"}" opacity="${active == null ? 0.76 : hot ? 1 : 0.12}" stroke-width="${hot ? 3 : 1.7}" marker-end="url(#${t})"><title>${e.from} → ${e.to} · ${esc(e.type)}</title></line>`,
        );
      }
    }
    for (const c of g.components) {
      const a = nodes.get(c.id),
        hot = c.id === active,
        missing = m["unmatched_" + side].includes(c.id);
      const color = hot ? "#075fce" : missing ? "#b63d1b" : "#087b70";
      const [l, t, b, d] = c.bbox;
      const shape =
        mode === "graph"
          ? `<circle cx="${a.x}" cy="${a.y}" r="${hot ? 10 : 7}" fill="${color}" stroke="white" stroke-width="2"/>`
          : `<rect x="${x + l * k - 2}" y="${y + t * k - 2}" width="${(b - l) * k + 4}" height="${(d - t) * k + 4}" rx="3" stroke="${color}" stroke-width="${hot ? 3 : 1.5}" fill="${color}" fill-opacity="${hot ? 0.17 : 0.025}" ${missing ? 'stroke-dasharray="5 3"' : ""}/>`;
      const label =
        hot || $("#numbers")?.checked
          ? `<text x="${a.x}" y="${mode === "graph" ? a.y - 13 : y + t * k - 5}" fill="${color}" font-size="16" stroke="white" stroke-width="4" paint-order="stroke" text-anchor="middle">${c.id}</text>`
          : "";
      overlay.push(
        `<g data-side="${side}" data-id="${c.id}"><title>№ ${c.id} · ${c.width} × ${c.height}</title>${shape}${label}</g>`,
      );
    }
  }
  if (mode === "pairs") {
    for (const p of [...m.pairs].sort(
      (a, b) => Number(a === pair) - Number(b === pair),
    )) {
      const a = pos[0].nodes.get(p.source_id),
        b = pos[1].nodes.get(p.render_id);
      const mid = top[0] + heights[0] + gap / 2,
        hot = p === pair;
      const weak = m.msn.pairs.some(
        (q) => q.source_id === p.source_id && q.score < 0.88,
      );
      layers.push(
        `<path d="M${a.x} ${a.y} C${a.x} ${mid} ${b.x} ${mid} ${b.x} ${b.y}" fill="none" stroke="${hot ? "#075fce" : weak ? "#b63d1b" : "#087b70"}" stroke-width="${hot ? 3.5 : 2}" opacity="${hot ? 1 : pair ? 0.23 : 0.58}" ${weak ? 'stroke-dasharray="6 4"' : ""}/>`,
      );
    }
  }
  const legend = {
    pairs:
      "Соответствия   ·   Пунктир — слабая пара (ниже 88) или компонент без пары",
    mask: "Компоненты   ·   Пунктир — нет пары",
    graph: "Направленные связи",
  };
  if (mode === "graph") {
    const labels = ["Слева", "Выше", "Степень", "Индекс", "Другие"];
    Object.values({ ...colors, other: "#63778c" }).forEach((color, i) => {
      const x = 340 + 115 * i;
      overlay.push(
        `<circle cx="${x}" cy="${height - 21}" r="6" fill="${color}"/><text x="${x + 12}" y="${height - 16}" font-size="15">${labels[i]}</text>`,
      );
    });
  }
  const defs = Object.entries({ ...colors, other: "#63778c" })
    .map(
      ([id, color]) =>
        `<marker id="${id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="${color}"/></marker>`,
    )
    .join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" font-family="DejaVu Sans, sans-serif" font-size="17" fill="#163249" role="img" aria-label="${legend[mode]}"><defs>${defs}</defs><rect width="100%" height="100%" fill="white"/>${layers.join("")}${overlay.join("")}<text x="24" y="${height - 16}" font-size="15">${legend[mode]}${pair ? "   ·   " + pair.source_id + " → " + pair.render_id : ""}</text></svg>`;
}
function downloadFigure() {
  const node = $("#drawing svg").cloneNode(true);
  node.removeAttribute("style");
  const url = URL.createObjectURL(
    new Blob([new XMLSerializer().serializeToString(node)], {
      type: "image/svg+xml",
    }),
  );
  const a = document.createElement("a");
  a.href = url;
  a.download = selected.id + "-" + mode + ".svg";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
