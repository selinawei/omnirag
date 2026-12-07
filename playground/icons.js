/* Icons for the playground: tool icons (16×16 stroke paths) and file-format icons (page / cylinder / thumbnail). */
(function () {
  const P = {
    sql: '<ellipse cx="8" cy="3.6" rx="5.3" ry="2"/><path d="M2.7 3.6v8.8c0 1.1 2.4 2 5.3 2s5.3-.9 5.3-2V3.6M2.7 8c0 1.1 2.4 2 5.3 2s5.3-.9 5.3-2"/>',
    card: '<rect x="1.6" y="3" width="12.8" height="10" rx="1.6"/><path d="M4.2 6.5h4.5M4.2 9.5h7"/>',
    search: '<circle cx="7" cy="7" r="4.4"/><path d="M10.4 10.4 14 14"/>',
    read: '<path d="M4 1.6h5l3.4 3.4v9.4H4z"/><path d="M9 1.6V5h3.4M6.2 8.4h3.6M6.2 11h3.6"/>',
    calc: '<path d="M12 2.6H4.2L8.6 8l-4.4 5.4H12"/>',
    llm: '<path d="M8 1.8l1.5 4.7 4.7 1.5-4.7 1.5L8 14.2l-1.5-4.7L1.8 8l4.7-1.5z"/>',
    check: '<path d="M3.2 8.6l3 3 6.6-7"/>',
    x: '<path d="M4.2 4.2l7.6 7.6M11.8 4.2l-7.6 7.6"/>',
    route: '<path d="M1.8 8h4.4l4.6-4.4M6.2 8l4.6 4.4M10.6 3.6h3v3M10.6 12.4h3v-3"/>',
    plan: '<path d="M2.4 3.4h2M2.4 8h2M2.4 12.6h2M6.6 3.4h7M6.6 8h7M6.6 12.6h7"/>',
    agent: '<rect x="2.6" y="5.2" width="10.8" height="8.4" rx="2.2"/><path d="M8 2.4v2.8M6 9.2v.1M10 9.2v.1"/>',
    shield: '<path d="M8 1.6l5.4 2v4.1c0 3.4-2.4 5.8-5.4 6.8-3-1-5.4-3.4-5.4-6.8V3.6z"/><path d="M5.6 8.1l1.8 1.8 3-3.4"/>',
    answer: '<path d="M2 3h12v8.4H6.4L3.4 14v-2.6H2z"/>',
    folder: '<path d="M1.6 4h4.8l1.6 1.6h6.4v8H1.6z"/>',
    play: '<path d="M4.5 2.8v10.4L13 8z" fill="currentColor"/>',
    pause: '<path d="M4.5 2.8v10.4M11.5 2.8v10.4" stroke-width="2.6"/>',
    restart: '<path d="M2.8 8a5.2 5.2 0 1 0 1.6-3.8"/><path d="M2.4 2.4v3.4h3.4"/>',
    skip: '<path d="M3 3l7 5-7 5zM12.6 3v10" fill="currentColor"/>',
    close: '<path d="M4 4l8 8M12 4l-8 8"/>',
    arrow: '<path d="M2 8h11M9 4l4 4-4 4"/>',
    sun: '<circle cx="8" cy="8" r="3"/><path d="M8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1"/>',
    table: '<rect x="1.8" y="2.6" width="12.4" height="10.8" rx="1.4"/><path d="M1.8 6.2h12.4M1.8 9.8h12.4M6 6.2v7.2"/>',
    chunks: '<path d="M2.4 3h11.2M2.4 6.3h11.2M2.4 9.7h7.6M2.4 13h9.2"/>',
    eye: '<path d="M1.4 8s2.4-4.6 6.6-4.6S14.6 8 14.6 8s-2.4 4.6-6.6 4.6S1.4 8 1.4 8z"/><circle cx="8" cy="8" r="2"/>',
    code: '<path d="M5.4 4.2L1.8 8l3.6 3.8M10.6 4.2L14.2 8l-3.6 3.8"/>',
    star: '<path d="M8 1.8l1.9 4 4.3.5-3.2 3 .9 4.3L8 11.4l-3.9 2.2.9-4.3-3.2-3 4.3-.5z"/>',
  };
  function icon(name, cls) {
    return `<svg class="ic ${cls || ''}" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${P[name] || P.read}</svg>`;
  }

  const FMT = {
    pdf: ['PDF', 'var(--f-pdf)'], docx: ['DOC', 'var(--f-doc)'], xlsx: ['XLS', 'var(--f-xls)'], csv: ['CSV', 'var(--f-csv)'],
    md: ['MD', 'var(--f-md)'], text: ['TXT', 'var(--f-md)'], xml: ['XML', 'var(--f-xml)'], pptx: ['PPT', 'var(--f-ppt)'],
    parquet: ['PQT', 'var(--f-pq)'], image: ['IMG', 'var(--f-img)'], sqlite: ['DB', 'var(--f-db)'],
  };
  const fmtLabel = (f) => (FMT[f] || [String(f).slice(0, 4).toUpperCase()])[0];
  const fmtColor = (f) => (FMT[f] || [0, 'var(--f-md)'])[1];

  /** A file icon: a page with a coloured band and the format, a cylinder for databases, a thumbnail for images. */
  function fileIcon(f, size) {
    const s = size || 44, c = fmtColor(f.format), lab = fmtLabel(f.format);
    if (f.format === 'image' && f.preview && f.preview.img) {
      return `<span class="fi thumb" style="width:${s}px;height:${s * 1.15}px;--c:${c}"><img src="${f.preview.img}" alt="" loading="lazy"><b>${lab}</b></span>`;
    }
    if (f.format === 'sqlite') {
      return `<svg class="fi" width="${s}" height="${s * 1.15}" viewBox="0 0 40 46" aria-hidden="true"><path d="M5 9v28c0 3.3 6.7 6 15 6s15-2.7 15-6V9" fill="var(--page)" stroke="${c}" stroke-width="2"/>`
        + `<ellipse cx="20" cy="9" rx="15" ry="6" fill="${c}"/><path d="M5 19c0 3.3 6.7 6 15 6s15-2.7 15-6M5 28c0 3.3 6.7 6 15 6s15-2.7 15-6" fill="none" stroke="${c}" stroke-width="1.6" opacity=".55"/>`
        + `<text x="20" y="40" text-anchor="middle" font-size="9" font-weight="700" fill="${c}">${lab}</text></svg>`;
    }
    return `<svg class="fi" width="${s}" height="${s * 1.15}" viewBox="0 0 40 46" aria-hidden="true"><path d="M5 2h21l9 9v33H5z" fill="var(--page)" stroke="var(--line-strong)" stroke-width="1.4" stroke-linejoin="round"/>`
      + `<path d="M26 2v9h9" fill="none" stroke="var(--line-strong)" stroke-width="1.4" stroke-linejoin="round"/>`
      + `<path d="M10 16h16M10 21h20M10 26h13" stroke="var(--line-strong)" stroke-width="1.6" stroke-linecap="round"/>`
      + `<rect x="1" y="30" width="30" height="12" rx="2.5" fill="${c}"/><text x="16" y="39.3" text-anchor="middle" font-size="8.6" font-weight="700" fill="#fff">${lab}</text></svg>`;
  }

  window.Icons = { icon, fileIcon, fmtLabel, fmtColor };
})();
