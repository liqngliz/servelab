// Manual court calibration: maps a tap on the overlay to display pixels of the video frame.
// The overlay covers the frame image exactly (same box), so the mapping is a plain scale with no letterbox.
export function toImage(el, clientX, clientY, width, height) {
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return [-1, -1];
    return [((clientX - r.left) / r.width) * width, ((clientY - r.top) / r.height) * height];
}
