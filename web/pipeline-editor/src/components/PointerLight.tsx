import { useEffect, useRef } from 'react';

const FOLLOW_MS = 80;
const LIFETIME_MS = 620;

export default function PointerLight() {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const light = ref.current!;
    const enabled = window.matchMedia('(any-pointer: fine) and (prefers-reduced-motion: no-preference) and (forced-colors: none)');
    let targetX = 0;
    let targetY = 0;
    let frame = 0;
    let previous = 0;
    let moved = 0;
    let x = 0;
    let y = 0;

    const hide = () => {
      cancelAnimationFrame(frame);
      frame = 0;
      light.hidden = true;
    };
    const paint = (now: number) => {
      const age = Math.max(0, now - moved) / LIFETIME_MS;
      if (age >= 1) return hide();
      const dt = Math.max(0, now - previous);
      previous = now;
      // Time-based easing keeps the same response on 60 Hz and high-refresh displays.
      const follow = 1 - Math.exp(-dt / FOLLOW_MS);
      x += (targetX - x) * follow;
      y += (targetY - y) * follow;
      light.style.transform = `translate3d(${x}px, ${y}px, 0) translate(-50%, -50%)`;
      light.style.opacity = String(1 - age * age);
      light.hidden = false;
      frame = requestAnimationFrame(paint);
    };
    const move = (event: PointerEvent) => {
      if (!enabled.matches || event.pointerType !== 'mouse' || event.buttons ||
          (event.target instanceof Element && event.target.closest('.wall.pure, input, textarea, [contenteditable="true"]'))) {
        hide();
        return;
      }
      targetX = event.clientX;
      targetY = event.clientY;
      moved = performance.now();
      if (frame) return;
      previous = moved;
      x = targetX;
      y = targetY;
      frame = requestAnimationFrame(paint);
    };

    window.addEventListener('pointermove', move, true);
    window.addEventListener('pointerdown', hide, true);
    document.documentElement.addEventListener('pointerleave', hide);
    window.addEventListener('blur', hide);
    enabled.addEventListener('change', hide);
    return () => {
      hide();
      window.removeEventListener('pointermove', move, true);
      window.removeEventListener('pointerdown', hide, true);
      document.documentElement.removeEventListener('pointerleave', hide);
      window.removeEventListener('blur', hide);
      enabled.removeEventListener('change', hide);
    };
  }, []);

  return <div ref={ref} className="pointer-light" aria-hidden="true" hidden />;
}
