/* More from us — landing interactions (vanilla JS, no dependencies) */
(() => {
  'use strict';
  const doc = document;
  const root = doc.documentElement;
  root.classList.add('js');
  window.addEventListener('error', () => root.classList.remove('js'));

  const $ = (sel, ctx = doc) => ctx.querySelector(sel);
  const $$ = (sel, ctx = doc) => Array.from(ctx.querySelectorAll(sel));
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

  $$('[data-year]').forEach((el) => { el.textContent = String(new Date().getFullYear()); });

  const header = $('[data-header]');
  const progressBar = $('[data-progress]');
  let ticking = false;
  const updateScrollUI = () => {
    ticking = false;
    const y = window.scrollY || 0;
    if (header) header.classList.toggle('is-scrolled', y > 14);
    if (progressBar) {
      const max = root.scrollHeight - window.innerHeight;
      const p = max > 0 ? Math.min(1, Math.max(0, y / max)) : 0;
      progressBar.style.transform = `scaleX(${p})`;
    }
  };
  const requestScrollUI = () => {
    if (ticking) return;
    ticking = true;
    window.requestAnimationFrame(updateScrollUI);
  };
  window.addEventListener('scroll', requestScrollUI, { passive: true });
  window.addEventListener('resize', requestScrollUI);
  updateScrollUI();

  const menuBtn = $('[data-menu-btn]');
  const nav = $('[data-nav]');
  const setMenu = (open) => {
    if (!menuBtn || !nav) return;
    menuBtn.setAttribute('aria-expanded', String(open));
    menuBtn.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
    nav.classList.toggle('is-open', open);
    if (header) header.classList.toggle('is-menu', open);
    doc.body.classList.toggle('nav-open', open);
  };
  if (menuBtn && nav) {
    const isOpen = () => menuBtn.getAttribute('aria-expanded') === 'true';
    menuBtn.addEventListener('click', (e) => { e.stopPropagation(); setMenu(!isOpen()); });
    nav.addEventListener('click', (e) => { const a = e.target.closest('a'); if (a && isOpen()) setMenu(false); });
    doc.addEventListener('keydown', (e) => { if (e.key === 'Escape' && isOpen()) setMenu(false); });
    doc.addEventListener('click', (e) => { if (isOpen() && header && !header.contains(e.target)) setMenu(false); });
    window.matchMedia('(min-width: 1001px)').addEventListener('change', (e) => { if (e.matches) setMenu(false); });
  }

  const revealEls = $$('[data-reveal]');
  $$('[data-stagger]').forEach((group) => {
    $$('[data-reveal]', group).forEach((el, i) => el.style.setProperty('--reveal-delay', `${Math.min(i, 5) * 60}ms`));
  });
  if (reduceMotion.matches || !('IntersectionObserver' in window)) {
    revealEls.forEach((el) => el.classList.add('is-in'));
  } else {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add('is-in');
        io.unobserve(entry.target);
      });
    }, { rootMargin: '0px 0px -6% 0px', threshold: 0.06 });
    revealEls.forEach((el) => io.observe(el));
  }
})();
