/* Browser-local VCAR navigation, injected into Viser's bundled client.
 * camera-controls owns the pose and emits the updates used by server renders.
 * Use its public pose APIs so mouse, keyboard and server restores agree.
 */
function __vcarUpdateNavigation(controls, held, delta) {
  if (controls === null) return;

  const lookDistance = 1;
  const poleMargin = Math.PI / 180;
  const rotationSpeed = window.__VCAR_ROTATION_SPEED__ ?? 1;
  const action = controls.constructor.ACTION;
  controls.mouseButtons.left = action.ROTATE;
  controls.mouseButtons.middle = action.ROTATE;
  controls.mouseButtons.right = action.ROTATE;
  controls.mouseButtons.wheel = action.NONE;
  controls.azimuthRotateSpeed = -rotationSpeed;
  controls.polarRotateSpeed = -rotationSpeed;
  controls.minPolarAngle = poleMargin;
  controls.maxPolarAngle = Math.PI - poleMargin;
  controls.minDistance = lookDistance;
  controls.maxDistance = lookDistance;

  if (!controls.__vcarRotateTo) {
    // Native rotateTo orbits the eye around a fixed target. Translate that
    // target by the opposite offset to keep the eye EXACTLY where it was.
    // Commit both operations without damping: independently interpolating an
    // orbit and its compensation would move the eye between pointer events.
    const rotateTo = controls.rotateTo;
    controls.__vcarRotateTo = rotateTo;
    controls.rotateTo = function (azimuth, polar) {
      const eye = this.getPosition();
      rotateTo.call(this, azimuth, polar, false);
      const target = this.getTarget().add(eye.sub(this.getPosition()));
      return this.moveTo(target.x, target.y, target.z, false);
    };
  }

  // Camera leases (freeze, annotation, gizmos) must block all navigation.
  if (!controls.enabled) return;

  // Read the controller's requested pose, including a just-received server
  // setLookAt. camera.position/quaternion may still be from the previous frame.
  // A unit-length target also survives Python's float32 pose snapshots; the
  // former 1e-4 target could round onto the eye after roaming far from origin.
  const eye = controls.getPosition();
  const target = controls.getTarget();
  const forward = target.clone().sub(eye);
  const distance = forward.length();
  if (distance === 0) return;
  forward.divideScalar(distance);
  if (Math.abs(distance - lookDistance) > 1e-6) {
    target.copy(eye).addScaledVector(forward, lookDistance);
    controls.setFocalOffset(0, 0, 0, false);
    controls.setLookAt(eye.x, eye.y, eye.z, target.x, target.y, target.z, false);
  }
  // setLookAt bypasses native polar bounds. Clamp a restored pole before
  // deriving screen-right, which is undefined when forward and up coincide.
  const polar = controls.polarAngle;
  if (polar < poleMargin || polar > Math.PI - poleMargin) {
    controls.rotateTo(controls.azimuthAngle, polar);
    target.copy(controls.getTarget());
    forward.copy(target).sub(controls.getPosition()).normalize();
  }

  const x = Number(held.has("KeyD")) - Number(held.has("KeyA"));
  const y = Number(held.has("KeyE")) - Number(held.has("KeyQ"));
  const z = Number(held.has("KeyW")) - Number(held.has("KeyS"));
  if (x === 0 && y === 0 && z === 0) return;

  // +screen-X is right, +screen-Y is up, forward follows the full pitched
  // view. The fixed up hint defines the horizon, not the Q/E movement axis.
  const right = forward.clone().cross(controls.camera.up).normalize();
  const up = right.clone().cross(forward).normalize();
  const step = 2 * Math.min(Math.max(delta, 0), 0.1)
    * (window.__VCAR_MOVEMENT_SPEED__ ?? 1);
  target.addScaledVector(right, x * step)
    .addScaledVector(up, y * step)
    .addScaledVector(forward, z * step);
  // Unlike dollyInFixed(false), moveTo marks the controller dirty, so W/S
  // alone emit the same camera updates as every other movement direction.
  controls.moveTo(target.x, target.y, target.z, false);
}
