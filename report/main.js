// Draws every <figure data-chart="..."> on the page from the data embedded in it.
const CHARTS = {qualityByType, qualityBySize, embedderPair, pairForest, poolGap, annTradeoff, oodProbe, buildTime,
  diskSize, bySize, answerQuality, answerByType, costPerQuestion, latencyRange, costVsQuality,
  abstention, rowForest, rowShares};

for (const figure of document.querySelectorAll("figure[data-chart]")) {
  try {
    const draw = CHARTS[figure.dataset.chart](data, JSON.parse(figure.dataset.args ?? "{}"));
    mount(figure, draw, draw.legend);
  } catch (error) {
    figure.dataset.drawn = "error";
    figure.querySelector(".plot").textContent =
      `This chart could not be drawn (${error.message}). The table view below has the same numbers.`;
  }
}
