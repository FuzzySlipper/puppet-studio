// One requested frame, or an animation loop while playing and visible.
export function createFrameScheduler(draw, { request, cancel, visible }) {
  let frame = null, playing = false, disposed = false, previous = null;
  function invalidate() {
    if (!disposed && visible() && frame === null) frame = request(tick);
  }
  function tick(now) {
    frame = null;
    if (disposed || !visible()) { previous = null; return; }
    const delta = previous === null ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = now;
    draw(playing ? delta : 0);
    if (playing) invalidate(); else previous = null;
  }
  return {
    invalidate,
    play(value, redraw = true) { playing = value; previous = null; if (playing || redraw) invalidate(); },
    visibilityChanged() {
      if (frame !== null) cancel(frame);
      frame = null; previous = null;
      invalidate();
    },
    dispose() { disposed = true; if (frame !== null) cancel(frame); frame = null; },
  };
}
