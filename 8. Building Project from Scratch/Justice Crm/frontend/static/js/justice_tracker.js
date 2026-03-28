/**
 * justice_tracker.js  —  Consumer Justice Portal
 * ------------------------------------------------
 * Manages the 4-step CrewAI pipeline progress indicator.
 *
 * Public API  (window.JusticeTracker):
 *   .step(n)      highlight step n  (1–4)
 *   .reset()      back to step 1 inactive
 *   .complete()   mark all steps done
 *
 * Expects elements:  [data-step="1"]…[data-step="4"]
 * CSS classes applied:  .step-done  .step-active  .step-pending
 */
(function () {
  "use strict";

  const STEPS = ["Claim Submitted", "Research", "Drafting", "Sent"];

  function getEls() {
    return Array.from(document.querySelectorAll("[data-step]"));
  }

  function setStep(n) {
    getEls().forEach((el) => {
      const s = parseInt(el.dataset.step, 10);
      el.classList.remove("step-done", "step-active", "step-pending");
      if (s < n)        el.classList.add("step-done");
      else if (s === n) el.classList.add("step-active");
      else              el.classList.add("step-pending");
    });
    document.dispatchEvent(new CustomEvent("tracker:step", { detail: { step: n, label: STEPS[n - 1] } }));
  }

  function reset()    { getEls().forEach(el => el.classList.remove("step-done","step-active","step-pending")); }
  function complete() { setStep(STEPS.length + 1); }

  window.JusticeTracker = { step: setStep, reset, complete, STEPS };
  document.addEventListener("DOMContentLoaded", reset);
})();
