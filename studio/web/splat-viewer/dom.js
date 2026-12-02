// Minimal zero-dependency DOM builders shared by the modular splat viewer.
export function node(tag, text, cls) {
  const n = document.createElement(tag);
  if (text != null) n.textContent = text;
  if (cls) n.className = cls;
  return n;
}

export function select(label, values, selected, changed) {
  const wrap = node('label', label + ' ');
  const s = node('select');
  s.setAttribute('aria-label', label);
  for (const [value, text] of values) {
    const o = node('option', text);
    o.value = value;
    s.append(o);
  }
  s.value = selected;
  s.onchange = () => changed(s.value);
  wrap.append(s);
  return wrap;
}
