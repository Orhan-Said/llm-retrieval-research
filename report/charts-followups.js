// Generic charts for the follow-up parts. A follow-up table is not inlined in the page's
// data, so these charts read nothing from `data`: the template picks the rows it needs,
// passes them as the figure's args, and the table view under the figure shows the same
// rows. No number is written in this file.
//
// Use from a template: build a list of plain dicts from rows(...) or pick(...), call
// m.chart("rowForest", dict(rows=that_list, margin=0.05), title, sub, caption) as a
// call block, and put m.table(that_list, columns) in its body, so the table view shows
// exactly the plotted rows. The router part (sections/followup_router.html.j2) has a
// worked example for rowShares. (Template tags are not written out here: the page
// builder's test forbids them anywhere in the built page, and this file is inlined.)
//
// rowForest(data, args): paired differences with their intervals, one row per comparison.
//   args.rows    [{label, diff, low, high, n?, group?, note?, tag?}, ...]   required
//                label: text on the axis; diff: the paired difference; low, high: its
//                interval (a row without both is skipped); n: count shown in the
//                tooltip; group: a name from args.groups; note: free text shown in
//                the tooltip; tag: a short word or two written in brackets on a line
//                of its own under the row's axis label, for what the dot cannot say
//                (for example the outcome of a pre-set rule that is not the interval).
//   args.margin  positive number, optional. Draws a grey band from -margin to +margin,
//                names it in the legend, and marks a row "(inside the margin)" (a second
//                line under its axis label, and a line of its tooltip) when
//                low >= -margin and high <= margin.
//   args.side    "both" (default) or "low", optional; "low" needs args.margin. For a
//                one-sided rule that reads only the interval's low end (non-inferiority):
//                no band is drawn, only a dashed rule at -margin, and a row is marked
//                "(low end above the margin)" (axis label and tooltip) when
//                low > -margin, whatever its high end. The legend names the rule as
//                read by the low end only.
//   args.marginTags  "pass" (default) or "all", optional; "all" needs args.margin. With
//                "pass" only a row that meets the margin rule is tagged, as above. With
//                "all" every row is tagged with the rule's outcome instead: "(pass)", or
//                "(fail, high end +0.031)" naming the end past the margin and its value
//                in the tooltip's format ("both ends" when both are past). For a rule
//                decided by an end that sits too close to the margin to see.
//   args.marginTicks  true, optional; needs args.margin. Adds ticks at -margin and
//                +margin (-margin only with args.side "low") to the x axis. A tick at
//                the axis's end that would crowd a margin tick is left out, and so are
//                the margin ticks when they would crowd the tick at zero.
//   args.intervalName  tooltip heading of the interval, default "95% interval". Set it
//                when low and high are an interval at another level, such as the 97.5%
//                interval a decision rule reads.
//   args.digits  integer from 0 to 6, optional. Writes the tooltip's difference and
//                interval with this many decimals (signed when args.format is "signed"),
//                for a rule that is decided past the format's own third decimal.
//   args.groups  ordered list of group names, optional. Default: the rows' own group
//                values in order of first appearance. Two or more groups get one colour
//                each, a legend, and each group's row is labelled with its group name
//                under a bold heading that holds the row label. At most 5 groups.
//   args.format  a key of `fmt` in charts-core.js, default "signed".
//   args.labelName, args.groupName, args.valueName, args.nName  tooltip headings,
//                default "Comparison", "Group", "Difference", "n".
//   args.marginLabel  legend text for the band, default "Equivalence margin, ±<margin>";
//                with args.side "low", legend text for the rule, default
//                "Margin at -<margin>, read by the low end only".
//   args.axisLabel  text under the x axis, default none.
//   A filled dot: the interval excludes zero. A ring: it includes zero. The legend names
//   only the kinds that are drawn. The x domain is symmetric around zero and covers every
//   interval and the margin. Filled dots and rings are one mark, so hovering shows one
//   tooltip, that of the nearest dot.
//
// rowShares(data, args): values on a 0 to 1 scale with optional intervals, one row each.
//   args.rows    [{label, value, low?, high?, n?, group?, mark?, note?}, ...]   required
//                value: the share; low, high: its interval (drawn only when both are
//                present); mark: "dot" (default, filled) or "ring" (open). Dots and
//                rings are one mark, so hovering shows one tooltip.
//   args.groups  as for rowForest (colour per group, legend, rows of one label dodged
//                into one lane per group under a bold heading, group name on each lane).
//   args.reference  [{value, label, row?, group?}, ...], optional. A thin grey rule at
//                `value` with `label` written next to it. `row` limits the rule to the
//                rows with that label, `group` to the rows of that group, both together
//                to their intersection; with neither the rule spans the whole chart.
//                The label sits in a line of its own under the rows it covers when
//                they share one label, at the top otherwise. A reference that matches
//                no row throws.
//   args.domain  [min, max], default [0, 1].
//   args.format  a key of `fmt`, default "share".
//   args.markLegend  {dot?, ring?}, optional legend text for the two mark kinds.
//   args.labelName, args.groupName, args.valueName, args.nName  tooltip headings,
//                default "Item", "Group", "Value", "n".
//   args.intervalName  as for rowForest, default "95% interval".
//   args.axisLabel  text under the x axis, default none.
//   Rows keep the order they are given in; with groups, a label's rows sit together at
//   the place where the label first appears.
//
// Both: a row with a missing value (null, empty or not a number: diff for rowForest,
// value for rowShares) is skipped. No row left throws an error, so the figure shows its
// fallback text. Every mark has a tooltip with the label, group, value, interval, n and
// note that are present. Long labels wrap; the left margin grows to at most 40% of the
// width, so a chart stays readable at 400px. Pass the same rows to m.table for the
// table view, so it shows exactly what is plotted.

const {rowForest, rowShares} = (() => {
  const CHAR = 6.6; // average width of one character of 12px text, in pixels
  const LINE = 13; // height of one line of axis text, in pixels

  const number = (v) => (v == null || v === "" || !Number.isFinite(Number(v)) ? null : Number(v));

  function wrap(text, max) {
    const lines = [];
    for (const word of String(text).split(/\s+/).filter(Boolean)) {
      const last = lines.length - 1;
      if (last >= 0 && lines[last].length + 1 + word.length <= max) lines[last] += ` ${word}`;
      else lines.push(word);
    }
    return lines.length ? lines : [""];
  }

  function formatter(name) {
    if (!(name in fmt)) throw new Error(`unknown format "${name}"`);
    return fmt[name];
  }

  // The rows that can be drawn, with their numbers cast and their group resolved.
  function clean(args, key, chart) {
    const given = Array.isArray(args.rows) ? args.rows : [];
    const rows = given.map((r) => ({...r, [key]: number(r[key]), low: number(r.low),
      high: number(r.high), n: number(r.n)})).filter((r) => r[key] != null);
    if (!rows.length) throw new Error(`${chart} was given no row with a value in args.rows`);
    const found = [...new Set(rows.map((r) => r.group).filter((g) => g != null))];
    const groups = args.groups ? [...args.groups, ...found.filter((g) => !args.groups.includes(g))]
      : found;
    if (groups.length > SERIES.length) {
      throw new Error(`${chart} draws at most ${SERIES.length} groups, got ${groups.length}`);
    }
    if (groups.length && rows.some((r) => r.group == null)) {
      throw new Error(`${chart}: every row needs a group once any row has one`);
    }
    return {rows: rows.map((r) => ({...r, gi: groups.length ? groups.indexOf(r.group) : 0})),
      groups};
  }

  // One lane per row on a band scale. Without groups a lane's axis text is the row's
  // label; with groups each label gets a heading lane and one lane per row under it,
  // labelled with the group name. `extra(row, chars)` adds lines under a lane's axis
  // text, wrapped at `chars` characters.
  function lanes(rows, groups, width, extra) {
    const cap = Math.max(90, Math.min(0.4 * width, 240));
    const tickChars = Math.floor((cap - 14) / CHAR);
    const headChars = Math.floor((width - 8) / CHAR);
    const list = [];
    if (groups.length) {
      const labels = [...new Set(rows.map((r) => r.label))];
      labels.forEach((label, li) => {
        list.push({key: `h${li}`, tick: [], header: wrap(label, headChars).join("\n"), band: li});
        for (const [gi, group] of groups.entries()) {
          rows.filter((r) => r.label === label && r.gi === gi).forEach((row, k) => {
            list.push({key: `r${li}.${gi}.${k}`, tick: [...wrap(group, tickChars), ...extra(row, tickChars)],
              row, band: li});
          });
        }
      });
    } else {
      rows.forEach((row, i) => list.push({key: `r${i}`,
        tick: [...wrap(row.label, tickChars), ...extra(row, tickChars)], row, band: i}));
    }
    return list;
  }

  // Sizes that follow from the lanes: the left margin fits the longest axis line, and
  // every lane is as tall as the tallest one needs.
  function geometry(list, width) {
    const longest = Math.max(4, ...list.flatMap((l) => l.tick.map((t) => t.length)));
    const marginLeft = Math.min(Math.ceil(longest * CHAR) + 14, Math.max(90, 0.4 * width));
    const lines = Math.max(1, ...list.map((l) => Math.max(l.tick.length,
      l.header ? l.header.split("\n").length : 0, l.refs ? 1 : 0)));
    const lane = Math.max(22, lines * LINE + 9);
    return {marginLeft, lane, height: 14 + 34 + list.length * lane};
  }

  // Tooltip channels for the fields a row has; an absent field is left out.
  function channels(names, format) {
    const out = {[names.label]: (r) => r.label};
    out[names.group] = (r) => r.group ?? undefined;
    out[names.value] = (r) => format(r[names.key]);
    out[names.interval] = (r) => (r.low != null && r.high != null
      ? `${format(r.low)} to ${format(r.high)}` : undefined);
    out[names.n] = (r) => (r.n != null ? r.n.toLocaleString("en") : undefined);
    if (names.inside) out[names.inside] = (r) => (r.inside ? "yes" : "no");
    out.Note = (r) => r.note ?? undefined;
    return out;
  }

  const colour = (r) => SERIES[r.gi];
  const tip = {lineWidth: 34, format: {x: false, y: false}};
  const headings = (list, marginLeft) => Plot.text(list.filter((l) => l.header),
    {y: "key", text: "header", frameAnchor: "left", textAnchor: "start", dx: 2 - marginLeft,
      fontWeight: 600, fill: "var(--ink)", stroke: SURFACE, strokeWidth: 4});
  const yScale = (list) => ({type: "band", domain: list.map((l) => l.key), padding: 0,
    label: null, tickSize: 0,
    tickFormat: (key) => list.find((l) => l.key === key).tick.join("\n")});
  const marked = (list) => list.filter((l) => l.row).map((l) => ({...l.row, key: l.key}));
  // Filled dots and rings as one mark, so that one pointer picks the nearest of them and
  // hovering shows a single tooltip. A ring is filled with the surface colour and
  // stroked with its group's; a filled dot the other way round, as `ring` draws it.
  const dots = (marks, x, open, tipChannels) => Plot.dot(marks, {y: "key", x, r: ring.r,
    strokeWidth: ring.strokeWidth, fill: (r) => (open(r) ? SURFACE : colour(r)),
    stroke: (r) => (open(r) ? colour(r) : ring.stroke), channels: tipChannels, tip});

  function rowForest(data, args) {
    const {rows, groups} = clean(args, "diff", "rowForest");
    const drawn = rows.filter((r) => r.low != null && r.high != null);
    if (!drawn.length) throw new Error("rowForest needs low and high on at least one row");
    const margin = number(args.margin);
    if (margin != null && margin <= 0) throw new Error("rowForest: args.margin must be positive");
    const side = args.side ?? "both";
    if (side !== "both" && side !== "low") {
      throw new Error(`rowForest: args.side must be "both" or "low", got "${side}"`);
    }
    const oneSided = side === "low";
    if (oneSided && margin == null) throw new Error('rowForest: args.side "low" needs args.margin');
    const marginTags = args.marginTags ?? "pass";
    if (marginTags !== "pass" && marginTags !== "all") {
      throw new Error(`rowForest: args.marginTags must be "pass" or "all", got "${marginTags}"`);
    }
    if (marginTags === "all" && margin == null) {
      throw new Error('rowForest: args.marginTags "all" needs args.margin');
    }
    if (args.marginTicks && margin == null) {
      throw new Error("rowForest: args.marginTicks needs args.margin");
    }
    const digits = args.digits == null ? null : number(args.digits);
    if (args.digits != null && !(Number.isInteger(digits) && digits >= 0 && digits <= 6)) {
      throw new Error("rowForest: args.digits must be a whole number from 0 to 6");
    }
    const signed = (args.format ?? "signed") === "signed";
    const format = digits == null ? formatter(args.format ?? "signed")
      : (v) => (v == null ? "" : `${signed && v > 0 ? "+" : ""}${v.toFixed(digits)}`);
    const plain = args.format == null || args.format === "signed" ? fmt.share
      : formatter(args.format);
    // Two-sided: the whole interval inside [-margin, margin]. One-sided: the low end
    // above -margin, the high end not read.
    const passes = (r) => margin != null && (oneSided ? r.low > -margin
      : r.low >= -margin && r.high <= margin);
    const placed = drawn.map((r) => ({...r, clear: r.low > 0 || r.high < 0, inside: passes(r)}));
    const reach = Math.max(margin ?? 0, ...placed.map((r) => Math.max(Math.abs(r.low),
      Math.abs(r.high), Math.abs(r.diff)))) || 1;
    const limit = d3.scaleLinear().domain([0, reach]).nice(4).domain()[1];
    const tick = (v) => (v > 0 && signed ? "+" : "") + String(Number(v.toFixed(4)));
    const names = {label: args.labelName ?? "Comparison", group: args.groupName ?? "Group",
      value: args.valueName ?? "Difference", n: args.nName ?? "n", key: "diff",
      interval: args.intervalName ?? "95% interval",
      inside: margin == null ? null : oneSided ? "Low end above the margin" : "Inside the margin"};
    const tipChannels = channels(names, format);
    const passTag = (chars) => (oneSided ? wrap("(low end above the margin)", chars)
      : ["(inside the margin)"]);
    // With marginTags "all": the rule's outcome for every row, and for a failing row the
    // end that is past the margin, with its value as the tooltip writes it.
    const failTag = (r) => {
      const lowOut = oneSided ? r.low <= -margin : r.low < -margin;
      const highOut = !oneSided && r.high > margin;
      return lowOut && highOut ? "(fail, both ends)"
        : lowOut ? `(fail, low end ${format(r.low)})` : `(fail, high end ${format(r.high)})`;
    };
    const ruleTag = (r, chars) => (marginTags === "all"
      ? wrap(r.inside ? "(pass)" : failTag(r), chars) : r.inside ? passTag(chars) : []);
    const extra = (r, chars) => [...ruleTag(r, chars),
      ...(r.tag != null && r.tag !== "" ? wrap(`(${r.tag})`, chars) : [])];
    // Ticks at the axis's ends and zero, and with marginTicks at the margin too. A margin
    // tick wins over an end tick it would crowd, and gives way to the tick at zero.
    const xTicks = (plotWidth) => {
      const px = (v) => (v / (2 * limit)) * plotWidth;
      const gap = 36;
      if (!args.marginTicks || px(margin) < gap) return [-limit, 0, limit];
      const ends = px(limit - margin) < gap ? [] : [-limit, limit];
      const marks = oneSided ? [-margin] : [-margin, margin];
      return [...new Set([...ends, ...marks, 0])].sort((a, b) => a - b);
    };
    const draw = (width) => {
      const list = lanes(placed, groups, width, extra);
      const {marginLeft, lane, height} = geometry(list, width);
      const marks = marked(list);
      return Plot.plot({
        ...base, width, height, marginLeft, marginTop: 14, marginBottom: 34, marginRight: 14,
        insetLeft: 6, insetRight: 6,
        x: {domain: [-limit, limit], ticks: xTicks(width - marginLeft - 14 - 12),
          tickFormat: tick, grid: true, label: args.axisLabel ?? null},
        y: yScale(list),
        marks: [
          ...(margin != null && !oneSided ? [Plot.rect([{x1: -margin, x2: margin}],
            {x1: "x1", x2: "x2", fill: MUTED, fillOpacity: 0.4})] : []),
          Plot.ruleX([0], {stroke: "var(--ink-2)", strokeOpacity: 0.7}),
          headings(list, marginLeft),
          Plot.ruleY(marks, {y: "key", x1: "low", x2: "high", stroke: colour, strokeWidth: 2,
            strokeLinecap: "round", strokeOpacity: 0.55}),
          // Over the interval lines, so a low end that crosses the rule shows the crossing.
          ...(oneSided ? [Plot.ruleX([-margin], {stroke: "var(--ink-2)", strokeWidth: 1.5,
            strokeDasharray: "5,4"})] : []),
          dots(marks, "diff", (r) => !r.clear, tipChannels),
        ],
      });
    };
    draw.minWidth = 300;
    const shapeColour = groups.length > 1 ? "var(--ink-2)" : SERIES[0];
    draw.legend = [
      ...(groups.length > 1 ? groups.map((g, i) => ({label: g, color: SERIES[i], shape: "dot"}))
        : []),
      ...(placed.some((r) => r.clear) ? [{label: "Interval excludes zero", color: shapeColour,
        shape: "dot"}] : []),
      ...(placed.some((r) => !r.clear) ? [{label: "Interval includes zero", color: shapeColour,
        shape: "ring"}] : []),
      ...(margin != null && !oneSided ? [{label: args.marginLabel
        ?? `Equivalence margin, ±${plain(margin)}`, color: MUTED, shape: "band"}] : []),
      ...(oneSided ? [{label: args.marginLabel
        ?? `Margin at -${plain(margin)}, read by the low end only`, color: "var(--ink-2)",
        shape: "dash"}] : []),
    ];
    return draw;
  }

  function rowShares(data, args) {
    const {rows, groups} = clean(args, "value", "rowShares");
    const domain = args.domain ?? [0, 1];
    const format = formatter(args.format ?? "share");
    const references = (args.reference ?? []).map((ref) => {
      const value = number(ref.value);
      if (value == null) throw new Error(`rowShares: reference "${ref.label}" has no value`);
      const hits = rows.filter((r) => (ref.row == null || r.label === ref.row)
        && (ref.group == null || r.group === ref.group));
      if (!hits.length) throw new Error(`rowShares: reference "${ref.label}" matches no row`);
      return {...ref, value, hits, whole: ref.row == null && ref.group == null};
    });
    const names = {label: args.labelName ?? "Item", group: args.groupName ?? "Group",
      value: args.valueName ?? "Value", n: args.nName ?? "n", key: "value",
      interval: args.intervalName ?? "95% interval"};
    const tipChannels = channels(names, format);
    const mid = (domain[0] + domain[1]) / 2;
    const tick = domain[0] === 0 && domain[1] === 1
      ? {ticks: [0, 0.5, 1], tickFormat: (v) => String(v)} : {ticks: 4};
    const draw = (width) => {
      const list = lanes(rows, groups, width, () => []);
      // A lane for each reference's label: under the rows it covers when they share one
      // label, otherwise at the top.
      const scoped = references.map((ref) => {
        const covered = list.filter((l) => ref.hits.includes(l.row));
        const bands = new Set(covered.map((l) => l.band));
        return {...ref, keys: covered.map((l) => l.key),
          band: !ref.whole && bands.size === 1 ? [...bands][0] : null};
      });
      const bands = [...new Set(scoped.map((ref) => ref.band))];
      const notes = bands.map((band, i) => ({key: `n${i}`, tick: [], band, refs: true}));
      // Insert from the bottom up, so an earlier insertion does not move a later place.
      const place = (note) => (note.band == null ? 0
        : list.map((l) => l.band).lastIndexOf(note.band) + 1);
      const ordered = notes.map((note) => ({note, at: place(note)})).sort((a, b) => b.at - a.at);
      const all = ordered.reduce((acc, {note, at}) => [...acc.slice(0, at), note, ...acc.slice(at)],
        list);
      const keyOf = new Map(notes.map((note) => [note.band, note.key]));
      const {marginLeft, height} = geometry(all, width);
      const segments = scoped.filter((ref) => !ref.whole)
        .flatMap((ref) => ref.keys.map((key) => ({key, value: ref.value})));
      const labels = scoped.map((ref) => ({key: keyOf.get(ref.band), value: ref.value,
        label: ref.label}));
      const marks = marked(all);
      const withInterval = marks.filter((r) => r.low != null && r.high != null);
      const label = (side) => Plot.text(labels.filter((l) => (l.value > mid) === (side === "end")),
        {x: "value", y: "key", text: "label", textAnchor: side, dx: side === "end" ? -4 : 4,
          fontSize: 11});
      return Plot.plot({
        ...base, width, height, marginLeft, marginTop: 14, marginBottom: 34, marginRight: 14,
        insetLeft: 6, insetRight: 6,
        x: {domain, ...tick, grid: true, label: args.axisLabel ?? null},
        y: yScale(all),
        marks: [
          Plot.ruleX(references.filter((ref) => ref.whole), {x: "value", stroke: "var(--ink-2)",
            strokeOpacity: 0.6}),
          Plot.tickX(segments, {x: "value", y: "key", stroke: "var(--ink-2)", strokeOpacity: 0.6}),
          label("start"), label("end"),
          headings(all, marginLeft),
          Plot.ruleY(withInterval, {y: "key", x1: "low", x2: "high", stroke: colour,
            strokeWidth: 2, strokeLinecap: "round", strokeOpacity: 0.55}),
          dots(marks, "value", (r) => r.mark === "ring", tipChannels),
        ],
      });
    };
    draw.minWidth = 300;
    const shapeColour = groups.length > 1 ? "var(--ink-2)" : SERIES[0];
    const legendItems = [
      ...(groups.length > 1 ? groups.map((g, i) => ({label: g, color: SERIES[i], shape: "dot"}))
        : []),
      ...(args.markLegend?.dot ? [{label: args.markLegend.dot, color: shapeColour, shape: "dot"}]
        : []),
      ...(args.markLegend?.ring ? [{label: args.markLegend.ring, color: shapeColour,
        shape: "ring"}] : []),
    ];
    if (legendItems.length) draw.legend = legendItems;
    return draw;
  }

  return {rowForest, rowShares};
})();
