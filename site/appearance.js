/* Resolve only appearance before paint. The page reads without scripts. */
(function () {
  'use strict';
  const key = 'quantized-decode-kernels.appearance.v1';
  const choices = ['auto', 'clair', 'obscur'];
  const root = document.documentElement;
  let choice = 'obscur';
  try {
    const saved = localStorage.getItem(key);
    if (choices.includes(saved)) choice = saved;
  } catch (_) { /* The unsaved Obscur default remains usable. */ }
  root.dataset.appearance = choice;
  document.addEventListener('DOMContentLoaded', () => {
    const control = document.getElementById('appearance');
    if (!control) return;
    control.value = choice;
    control.disabled = false;
    control.addEventListener('change', () => {
      choice = choices.includes(control.value) ? control.value : 'obscur';
      root.dataset.appearance = choice;
      try { localStorage.setItem(key, choice); }
      catch (_) { /* The choice still holds for this visit. */ }
    });
  });
})();
