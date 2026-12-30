import { useEffect, useRef } from 'react';

export default function PointerHalo() {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const halo = ref.current!;
    const enabled = window.matchMedia('(any-pointer: fine) and (prefers-reduced-motion: no-preference)');
    let frame = 0;
    let idle = 0;
    let x = 0;
    let y = 0;

    const hide = () => {
      cancelAnimationFrame(frame);
      frame = 0;
      window.clearTimeout(idle);
      halo.classList.remove('visible');
    };
    const paint = () => {
      frame = 0;
      halo.style.transform = `translate3d(${x}px, ${y}px, 0) translate(-50%, -50%)`;
      halo.classList.add('visible');
      window.clearTimeout(idle);
      idle = window.setTimeout(hide, 1200);
    };
    const move = (event: PointerEvent) => {
      if (!enabled.matches || event.pointerType !== 'mouse' || event.buttons ||
          (event.target instanceof Element && event.target.closest('.wall.pure, input, textarea, [contenteditable="true"]'))) {
        hide();
        return;
      }
      // Keep only the last position in each frame. The editor graph never re-renders.
      x = event.clientX;
      y = event.clientY;
      if (!frame) frame = requestAnimationFrame(paint);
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

  return <div ref={ref} className="pointer-halo" aria-hidden="true" />;
}
