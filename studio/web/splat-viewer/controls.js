import { node, select } from './dom.js';

export function mountSplatOptions(panel, source, { setLayer, setFinish, setOpacity, setRootMotion, opacityModes = ['off'] }) {
  const root = node('div', null, 'wb-splat-options');
  const pretty = name => name.charAt(0).toUpperCase() + name.slice(1);
  const layer = select('Layer', [['off', 'Off'], ...Object.entries(source.layers)
    .map(([key, { name, mode }]) => [key, `${pretty(name)} · ${pretty(mode)}`])], 'off', setLayer);
  const opacityLabels = {
    off: 'Off (original)',
    core: 'Inset core · matte (2A)',
    'core-depth': 'Inset core · depth-only',
    'core-inspect': 'Inset core · inspect mesh',
    backface: 'Backface + norm (2B)',
  };
  const opacity = select('Opacity', opacityModes.map(id => [id, opacityLabels[id] ?? pretty(id)]),
    'off', value => setOpacity?.(value));
  const rootMotion = node('input');
  rootMotion.type = 'checkbox';
  rootMotion.onchange = () => setRootMotion(rootMotion.checked);
  const motion = node('label');
  motion.append(rootMotion, ' Root motion');

  let blockSize = 5, colour = Object.keys(source.palettes)[0] ?? 'nopalette', strength = 1;
  const finish = select('Finish', [['native', 'Native'], ['pixel', 'Pixel'], ['sharpen', 'Sharpen']],
    'native', kind => setFinish(kind === 'pixel' ? `pixel:${blockSize}:${colour}` :
      kind === 'sharpen' ? `sharpen:${strength}` : 'native'));
  const palette = select('Palette', [...Object.keys(source.palettes).map(id => [id, id]),
    ['nopalette', 'None']], colour, id => { colour = id; setFinish(`pixel:${blockSize}:${id}`); });
  const number = (name, min, max, step, value, change) => {
    const label = node('label', name);
    const input = node('input');
    Object.assign(input, { type: 'number', min, max, step, value });
    input.onchange = () => change(input.value);
    label.append(input);
    return label;
  };
  const block = number('Pixel size', 1, 16, 1, blockSize, n => setFinish(`pixel:${n}:${colour}`));
  const sharpen = number('Sharpen strength', 0, 1, 0.1, strength, n => setFinish(`sharpen:${n}`));
  const notice = node('output');
  notice.setAttribute('role', 'status');
  root.append(layer, opacity, motion, finish, palette, block, sharpen, notice);
  panel.append(root);
  const choose = (row, value) => { row.querySelector('select').value = value; };
  return {
    update(state) {
      const [kind, setting, name] = state.finish.split(':');
      if (kind === 'pixel') { blockSize = Number(setting); colour = name; }
      if (kind === 'sharpen') strength = Number(setting);
      layer.hidden = !Object.keys(source.layers).length;
      opacity.hidden = opacityModes.length <= 1;
      motion.hidden = !!source.rig || state.clip === 'rest';
      rootMotion.checked = state.rootMotion;
      choose(layer, state.layer); choose(opacity, state.opacity ?? 'off'); choose(finish, kind); choose(palette, colour);
      block.hidden = palette.hidden = kind !== 'pixel';
      sharpen.hidden = kind !== 'sharpen';
      block.querySelector('input').value = blockSize;
      sharpen.querySelector('input').value = strength;
      notice.textContent = state.notice;
    },
    dispose() { root.remove(); },
  };
}
