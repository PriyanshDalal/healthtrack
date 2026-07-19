const steps = document.querySelectorAll(".form-step");

const previousBtn = document.getElementById("previousBtn");
const nextBtn = document.getElementById("nextBtn");
const analyzeBtn = document.getElementById("analyzeBtn");

const stepText = document.getElementById("stepText");
const progressPercent = document.getElementById("progressPercent");
const progressFill = document.getElementById("progressFill");

const healthForm = document.getElementById("healthForm");

let currentStep = 1;

function showStep(step) {

    steps.forEach((item) => {
        item.classList.remove("active");
    });

    document
        .querySelector(`[data-step="${step}"]`)
        .classList.add("active");


    const percentage = Math.round(
        (step / steps.length) * 100
    );


    stepText.textContent =
        `Step ${step} of ${steps.length}`;

    progressPercent.textContent =
        `${percentage}% Complete`;

    progressFill.style.width =
        `${percentage}%`;


    previousBtn.style.visibility =
        step === 1 ? "hidden" : "visible";


    if (step === steps.length) {

        nextBtn.style.display = "none";
        analyzeBtn.style.display = "block";

    } else {

        nextBtn.style.display = "block";
        analyzeBtn.style.display = "none";

    }

}


function validateCurrentStep() {

    const currentStepElement =
        document.querySelector(
            `[data-step="${currentStep}"]`
        );

    const fields =
        currentStepElement.querySelectorAll(
            "input, select"
        );


    for (const field of fields) {

        if (!field.checkValidity()) {

            field.reportValidity();

            return false;

        }

    }

    return true;

}


nextBtn.addEventListener("click", () => {

    if (!validateCurrentStep()) {
        return;
    }

    if (currentStep < steps.length) {

        currentStep++;

        showStep(currentStep);

        window.scrollTo({
            top: 0,
            behavior: "smooth"
        });

    }

});


previousBtn.addEventListener("click", () => {

    if (currentStep > 1) {

        currentStep--;

        showStep(currentStep);

    }

});


healthForm.addEventListener("submit", (event) => {

    if (!validateCurrentStep()) {
        event.preventDefault();
    }

});


showStep(currentStep);