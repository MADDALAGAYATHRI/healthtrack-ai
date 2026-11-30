// Progressive enhancement: tap-to-add symptom chips that stay in sync with the textarea.
// The form works fine without this file.
(function () {
  var field = document.getElementById("symptoms");
  var chips = Array.prototype.slice.call(document.querySelectorAll(".chip"));
  if (!field || !chips.length) return;

  function terms() {
    return field.value.split(/[,;\n]+/).map(function (t) { return t.trim().toLowerCase(); }).filter(Boolean);
  }

  function sync() {
    var current = terms();
    chips.forEach(function (chip) {
      chip.setAttribute("aria-pressed", String(current.indexOf(chip.dataset.symptom) !== -1));
    });
  }

  chips.forEach(function (chip) {
    chip.hidden = false; // chips are hidden by default so no-JS users do not see dead buttons
    chip.addEventListener("click", function () {
      var symptom = chip.dataset.symptom;
      var current = terms();
      var index = current.indexOf(symptom);
      if (index === -1) current.push(symptom); else current.splice(index, 1);
      field.value = current.join(", ");
      sync();
    });
  });

  field.addEventListener("input", sync);
  sync();
})();
