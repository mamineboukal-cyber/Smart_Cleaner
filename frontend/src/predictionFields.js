export function pretty(name = "") {
  const words = name.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_-]+/g, " ").trim()
    .replace(/\b(dh|mad|usd|eur|kg|km|pct)$/i, "").trim() || name;
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function unit(name = "") {
  const suffix = name.match(/_(dh|mad|usd|eur|kg|km|pct)$/i)?.[1]?.toLowerCase();
  return ({dh:"DH",mad:"MAD",usd:"USD",eur:"EUR",kg:"kg",km:"km",pct:"%"})[suffix] || "";
}

export function formValues(model, options, row) {
  return Object.entries(model.inputs).map(([key]) => {
    const value = row[key];
    if (!options.has(key)) return String(value);
    const index = options.get(key).indexOf(value);
    if (index < 0) throw new Error("Invalid model category");
    return String(index);
  });
}
