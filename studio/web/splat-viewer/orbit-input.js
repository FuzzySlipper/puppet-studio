import { MOUSE, Spherical, Vector3 } from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// Both browser viewports use the same drag, wheel and keyboard navigation.
export function bindOrbitInput(camera, canvas) {
  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = false;
  controls.mouseButtons = { LEFT: MOUSE.ROTATE, MIDDLE: MOUSE.PAN, RIGHT: MOUSE.PAN };
  function keydown(event) {
    const step = 0.12;
    if (event.key === '+' || event.key === '=') camera.position.lerp(controls.target, step);
    else if (event.key === '-') camera.position.lerp(controls.target, -step);
    else if (event.key.startsWith('Arrow')) {
      const offset = camera.position.clone().sub(controls.target);
      if (event.shiftKey) {
        const pan = new Vector3(event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0,
          event.key === 'ArrowUp' ? 1 : event.key === 'ArrowDown' ? -1 : 0, 0)
          .applyQuaternion(camera.quaternion).multiplyScalar(offset.length() * 0.04);
        camera.position.add(pan); controls.target.add(pan);
      } else {
        const spherical = new Spherical().setFromVector3(offset);
        spherical.theta += event.key === 'ArrowLeft' ? -step : event.key === 'ArrowRight' ? step : 0;
        spherical.phi += event.key === 'ArrowUp' ? -step : event.key === 'ArrowDown' ? step : 0;
        spherical.makeSafe();
        camera.position.copy(controls.target).add(new Vector3().setFromSpherical(spherical));
      }
    } else return;
    event.preventDefault(); controls.update();
  }
  canvas.addEventListener('keydown', keydown);
  return { controls, dispose() { canvas.removeEventListener('keydown', keydown); controls.dispose(); } };
}
