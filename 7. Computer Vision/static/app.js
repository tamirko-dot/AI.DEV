document.addEventListener("DOMContentLoaded", function () {
    var exerciseEl = document.getElementById("exercise");
    var repsEl = document.getElementById("reps");
    var qualityEl = document.getElementById("quality");
    var qualityCard = document.getElementById("quality-card");
    var feedbackEl = document.getElementById("feedback");
    var fpsEl = document.getElementById("fps");
    var resetBtn = document.getElementById("reset-btn");

    function connectSSE() {
        var source = new EventSource("/metrics");

        source.onmessage = function (event) {
            var data = JSON.parse(event.data);

            exerciseEl.textContent = data.exercise_he || "ממתין...";
            repsEl.textContent = data.reps;
            qualityEl.textContent = data.quality_he || "ממתין";
            feedbackEl.textContent = data.feedback_he || "עמדו מול המצלמה כדי להתחיל";
            fpsEl.textContent = data.fps + " FPS";

            qualityCard.className = "metric-card quality-card " + (data.quality || "neutral");
        };

        source.onerror = function () {
            source.close();
            setTimeout(connectSSE, 2000);
        };
    }

    resetBtn.addEventListener("click", function () {
        fetch("/reset", { method: "POST" }).then(function () {
            repsEl.textContent = "0";
            resetBtn.textContent = "אופס!";
            setTimeout(function () {
                resetBtn.textContent = "איפוס חזרות";
            }, 800);
        });
    });

    connectSSE();
});
