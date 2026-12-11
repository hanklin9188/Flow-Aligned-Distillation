// Presentation-only controls; no experiment, model or benchmark execution.
const root = document.documentElement;
const toggle = document.querySelector('#theme-toggle');
try {
  const saved = localStorage.getItem('fad-theme');
  if (saved === 'dark' || saved === 'light') root.dataset.theme = saved;
} catch (_) { /* The page remains readable when storage is unavailable. */ }
if (toggle) toggle.addEventListener('click', () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark';
  try { localStorage.setItem('fad-theme', root.dataset.theme); } catch (_) {}
});
document.querySelectorAll('.reveal').forEach(element => element.classList.add('visible'));
