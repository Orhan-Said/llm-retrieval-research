
"use strict";
// The grading page. It reads its cards from the JSON block, keeps progress in this
// browser's localStorage, and exports a JSON file with exactly the keys the ingest
// step accepts. Texts are put into the page with textContent, never as markup. The
// export holds no name, note, time of day or anything else about the person.
(function () {
  const root = document.getElementById("sheet");
  const LABELS = root.dataset.labels.split(" ");
  const MAX_SECONDS = Number(root.dataset.maxSeconds);
  const NAMES = { full: "Full", partial: "Partial", wrong: "Wrong", cannot_judge: "Cannot judge" };
  const SCHEMA = "lrr.judge_cal.export/1";
  const data = JSON.parse(document.getElementById("data").textContent);
  const STORE = "lrr.judge_cal." + data.sheet;
  const ITEMS = new Set();
  const CARDS = new Set();
  data.cards.forEach(function (card) {
    CARDS.add(card.card);
    card.items.forEach(function (item) { ITEMS.add(item.item); });
  });
  const $ = function (id) { return document.getElementById(id); };

  let state = fresh();
  let position = 0;
  let selected = 0;

  function fresh() {
    return { declared_blind: false, grades: {}, cards: {} };
  }

  // Keeps only what this sheet knows: its own items and cards, allowed labels,
  // whole seconds within the cap. Anything else in a saved or imported file is dropped.
  function cleaned(value) {
    const out = fresh();
    if (!value || typeof value !== "object") return out;
    out.declared_blind = value.declared_blind === true;
    const grades = value.grades && typeof value.grades === "object" ? value.grades : {};
    Object.keys(grades).forEach(function (item) {
      if (ITEMS.has(item) && LABELS.indexOf(grades[item]) >= 0) out.grades[item] = grades[item];
    });
    const cards = value.cards && typeof value.cards === "object" ? value.cards : {};
    Object.keys(cards).forEach(function (card) {
      const entry = cards[card];
      if (!CARDS.has(card) || !entry || typeof entry !== "object") return;
      const seconds = Number.isInteger(entry.seconds) ? entry.seconds : 0;
      out.cards[card] = {
        seconds: Math.max(0, Math.min(MAX_SECONDS, seconds)),
        reference_flag: entry.reference_flag === true,
      };
    });
    return out;
  }

  function save() {
    localStorage.setItem(STORE, JSON.stringify(state));
  }

  function load() {
    const saved = localStorage.getItem(STORE);
    if (saved !== null) state = cleaned(JSON.parse(saved));
  }

  function entry(card) {
    if (!state.cards[card]) state.cards[card] = { seconds: 0, reference_flag: false };
    return state.cards[card];
  }

  function exported() {
    const cards = {};
    data.cards.forEach(function (card) {
      const known = state.cards[card.card] || { seconds: 0, reference_flag: false };
      cards[card.card] = { seconds: known.seconds, reference_flag: known.reference_flag };
    });
    return {
      schema: SCHEMA, sheet: data.sheet, declared_blind: state.declared_blind,
      grades: Object.assign({}, state.grades), cards: cards,
    };
  }

  function say(text) {
    $("message").textContent = text;
  }

  function progress() {
    const graded = Object.keys(state.grades).length;
    $("progress").textContent = graded + " of " + ITEMS.size + " answers graded";
  }

  function render() {
    const card = data.cards[position];
    $("position").textContent = "Card " + (position + 1) + " of " + data.cards.length;
    $("question").textContent = card.question;
    $("reference").textContent = card.reference;
    $("flag").checked = entry(card.card).reference_flag;
    $("blind").checked = state.declared_blind;
    const list = $("items");
    list.replaceChildren();
    card.items.forEach(function (item, index) {
      const row = document.createElement("li");
      row.className = index === selected ? "selected" : "";
      if (index === selected) row.setAttribute("aria-current", "true");
      const text = document.createElement("p");
      text.className = "text";
      text.textContent = item.text;
      const buttons = document.createElement("div");
      buttons.className = "labels";
      LABELS.forEach(function (label, number) {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = (number + 1) + " " + NAMES[label];
        button.setAttribute("aria-pressed", String(state.grades[item.item] === label));
        button.addEventListener("click", function () {
          selected = index;
          grade(label);
        });
        buttons.appendChild(button);
      });
      row.append(text, buttons);
      list.appendChild(row);
    });
    progress();
  }

  function grade(label) {
    const item = data.cards[position].items[selected];
    state.grades[item.item] = label;
    save();
    render();
  }

  function move(step) {
    const next = position + step;
    if (next < 0 || next >= data.cards.length) return;
    position = next;
    selected = 0;
    render();
  }

  function choose(step) {
    const count = data.cards[position].items.length;
    selected = Math.max(0, Math.min(count - 1, selected + step));
    render();
  }

  function flag(value) {
    entry(data.cards[position].card).reference_flag = value;
    save();
    render();
  }

  function download() {
    const text = JSON.stringify(exported(), null, 1);
    $("exported").value = text;
    const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = "judge_cal__" + data.sheet + ".json";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    say("Exported " + Object.keys(state.grades).length + " grades.");
  }

  function restore(file) {
    const reader = new FileReader();
    reader.addEventListener("load", function () {
      let value;
      try {
        value = JSON.parse(String(reader.result));
      } catch (error) {
        say("That file is not an exported sheet: it is not JSON.");
        return;
      }
      if (!value || value.schema !== SCHEMA || value.sheet !== data.sheet) {
        say("That file was exported from another sheet, so nothing was restored.");
        return;
      }
      state = cleaned(value);
      save();
      render();
      say("Restored " + Object.keys(state.grades).length + " grades.");
    });
    reader.readAsText(file);
  }

  // The timer counts whole seconds while a card is shown and the page has focus,
  // up to the cap: a card open longer than that was left, not graded.
  function tick() {
    if (document.hidden || !document.hasFocus()) return;
    const known = entry(data.cards[position].card);
    if (known.seconds >= MAX_SECONDS) return;
    known.seconds += 1;
    save();
  }

  document.addEventListener("keydown", function (event) {
    // Text fields keep their keys. A checkbox does not need them, and clicking one
    // focuses it, so the keys must still grade while it has the focus.
    const target = event.target;
    if (target instanceof HTMLTextAreaElement) return;
    if (target instanceof HTMLInputElement && target.type !== "checkbox") return;
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const number = ["1", "2", "3", "4"].indexOf(event.key);
    if (number >= 0) {
      grade(LABELS[number]);
    } else if (event.key === "ArrowUp") {
      choose(-1);
    } else if (event.key === "ArrowDown") {
      choose(1);
    } else if (event.key === "ArrowLeft") {
      move(-1);
    } else if (event.key === "ArrowRight") {
      move(1);
    } else if (event.key === "r" || event.key === "R") {
      flag(!entry(data.cards[position].card).reference_flag);
    } else {
      return;
    }
    event.preventDefault();
  });
  $("previous").addEventListener("click", function () { move(-1); });
  $("next").addEventListener("click", function () { move(1); });
  $("flag").addEventListener("change", function (event) { flag(event.target.checked); });
  $("blind").addEventListener("change", function (event) {
    state.declared_blind = event.target.checked;
    save();
  });
  $("export").addEventListener("click", download);
  $("import").addEventListener("change", function (event) {
    const files = event.target.files;
    if (files && files.length) restore(files[0]);
    event.target.value = "";
  });
  $("clear").addEventListener("click", function () {
    if (!window.confirm("Clear the progress saved in this browser for this sheet?")) return;
    localStorage.removeItem(STORE);
    state = fresh();
    render();
    say("Saved progress cleared.");
  });

  load();
  render();
  setInterval(tick, 1000);
})();
