/*=========================================================
    AI HANDWRITING RECOGNITION
    SCRIPT.JS
    PART 1
=========================================================*/


/*==============================
    DOM ELEMENTS
==============================*/

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

const predictBtn = document.getElementById("predictBtn");
const clearBtn = document.getElementById("clearBtn");

const themeToggle = document.getElementById("themeToggle");

const loading = document.getElementById("loading");

const predictionText = document.getElementById("predictionText");
const confidenceText = document.getElementById("confidenceText");
const processingTime = document.getElementById("processingTime");
const copyPredictionBtn = document.getElementById("copyPredictionBtn");

const previewImage = document.getElementById("previewImage");

const confidenceList = document.getElementById("confidenceList");

const toast = document.getElementById("toast");


/*==============================
    CANVAS SETTINGS
==============================*/

let drawing = false;

ctx.fillStyle = "white";
ctx.fillRect(0, 0, canvas.width, canvas.height);

ctx.strokeStyle = "black";
ctx.lineWidth = 18;
ctx.lineCap = "round";
ctx.lineJoin = "round";


/*==============================
    MODEL INPUT PREVIEW
==============================*/

function createBlankModelPreview() {

    const previewCanvas = document.createElement("canvas");
    previewCanvas.width = 28;
    previewCanvas.height = 28;

    const previewCtx = previewCanvas.getContext("2d");
    previewCtx.fillStyle = "black";
    previewCtx.fillRect(0, 0, 28, 28);

    return previewCanvas.toDataURL("image/png");

}

function showModelPreview(imageSource) {

    previewImage.src = imageSource;

}


/*==============================
    COPY PREDICTION
==============================*/

async function copyPrediction() {

    const character = predictionText.textContent;

    if (!character || character === "-") return;

    try {

        await navigator.clipboard.writeText(character);
        showToast(`Copied "${character}"`);

    }
    catch (error) {

        const copyField = document.createElement("textarea");
        copyField.value = character;
        copyField.setAttribute("readonly", "");
        copyField.style.position = "fixed";
        copyField.style.opacity = "0";
        document.body.appendChild(copyField);
        copyField.select();

        const copied = document.execCommand("copy");
        copyField.remove();

        showToast(copied ? `Copied "${character}"` : "Unable to copy character");

    }

}

copyPredictionBtn.addEventListener("click", copyPrediction);


/*==============================
    MOUSE DRAWING
==============================*/

function startDrawing(e){

    drawing = true;

    ctx.beginPath();

    draw(e);

}

function stopDrawing(){

    drawing = false;

    ctx.beginPath();

}

function draw(e){

    if(!drawing) return;

    const rect = canvas.getBoundingClientRect();

    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    ctx.lineTo(

        (e.clientX - rect.left) * scaleX,

        (e.clientY - rect.top) * scaleY

    );

    ctx.stroke();

    ctx.beginPath();

    ctx.moveTo(

        (e.clientX - rect.left) * scaleX,

        (e.clientY - rect.top) * scaleY

    );

}


/*==============================
    TOUCH DRAWING
==============================*/

canvas.addEventListener("touchstart", function(e){

    e.preventDefault();

    drawing = true;

    ctx.beginPath();

});

canvas.addEventListener("touchmove", function(e){

    e.preventDefault();

    if(!drawing) return;

    const touch = e.touches[0];

    const rect = canvas.getBoundingClientRect();

    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;

    const x = (touch.clientX - rect.left) * scaleX;
    const y = (touch.clientY - rect.top) * scaleY;

    ctx.lineTo(x, y);

    ctx.stroke();

    ctx.beginPath();

    ctx.moveTo(x, y);

});

canvas.addEventListener("touchend", function(){

    drawing = false;

    ctx.beginPath();

});


/*==============================
    MOUSE EVENTS
==============================*/

canvas.addEventListener("mousedown", startDrawing);

canvas.addEventListener("mouseup", stopDrawing);

canvas.addEventListener("mouseleave", stopDrawing);

canvas.addEventListener("mousemove", draw);


/*==============================
    CLEAR BUTTON
==============================*/

clearBtn.addEventListener("click", ()=>{

    ctx.clearRect(0,0,canvas.width,canvas.height);

    ctx.fillStyle="white";

    ctx.fillRect(0,0,canvas.width,canvas.height);

    resetPrediction();

    showToast("Canvas cleared");

});


/*==============================
    THEME
==============================*/

function loadTheme(){

    const saved = localStorage.getItem("theme");

    if(saved==="light"){

        document.body.classList.add("light");

        themeToggle.innerHTML='<i class="fa-solid fa-sun"></i>';

    }

}

loadTheme();

themeToggle.addEventListener("click",()=>{

    document.body.classList.toggle("light");

    if(document.body.classList.contains("light")){

        localStorage.setItem("theme","light");

        themeToggle.innerHTML='<i class="fa-solid fa-sun"></i>';

    }

    else{

        localStorage.setItem("theme","dark");

        themeToggle.innerHTML='<i class="fa-solid fa-moon"></i>';

    }

});


/*==============================
    TOAST
==============================*/

function showToast(message){

    toast.textContent = message;

    toast.classList.add("show");

    setTimeout(()=>{

        toast.classList.remove("show");

    },2500);

}


/*==============================
    SIDEBAR PLACEHOLDER
==============================*/

confidenceList.innerHTML=`

<div class="empty-sidebar">

<i class="fa-solid fa-chart-column"></i>

<p>

Draw a character and click Predict to see the AI confidence scores.

</p>

</div>

`;
















/*=========================================================
    PART 2
    CONNECT TO FLASK
=========================================================*/


/*==============================
    PREDICT BUTTON
==============================*/

predictBtn.addEventListener("click", async () => {

    // Show loading
    loading.classList.remove("hidden");

    predictBtn.disabled = true;
    predictBtn.innerHTML =
        '<i class="fa-solid fa-spinner fa-spin"></i> Predicting...';

    try {

        // Convert canvas to PNG Blob
        const blob = await new Promise(resolve => {
            canvas.toBlob(resolve, "image/png");
        });

        const formData = new FormData();
        formData.append("image", blob, "digit.png");

        // Send to Flask
        const response = await fetch("/predict", {

            method: "POST",

            body: formData

        });

        if (!response.ok) {

            throw new Error("Server Error");

        }

        const data = await response.json();

        if (data.error) {

            throw new Error(data.error);

        }

        // Hide loading
        loading.classList.add("hidden");

        // Enable button
        predictBtn.disabled = false;

        predictBtn.innerHTML =
            '<i class="fa-solid fa-wand-magic-sparkles"></i> Predict';

        // Update prediction
        updatePrediction(data);

        // Toast
        showToast("Prediction completed successfully");

    }

    catch (error) {

        console.error(error);

        loading.classList.add("hidden");

        predictBtn.disabled = false;

        predictBtn.innerHTML =
            '<i class="fa-solid fa-wand-magic-sparkles"></i> Predict';

        showToast(error.message || "Prediction failed");

    }

});


/*==============================
    LOADING HELPER
==============================*/

function showLoading(){

    loading.classList.remove("hidden");

}

function hideLoading(){

    loading.classList.add("hidden");

}


/*==============================
    DISABLE BUTTON
==============================*/

function disablePredict(){

    predictBtn.disabled = true;

    predictBtn.innerHTML =
        '<i class="fa-solid fa-spinner fa-spin"></i> Predicting...';

}


/*==============================
    ENABLE BUTTON
==============================*/

function enablePredict(){

    predictBtn.disabled = false;

    predictBtn.innerHTML =
        '<i class="fa-solid fa-wand-magic-sparkles"></i> Predict';

}





























/*=========================================================
    PART 3
    UPDATE UI
=========================================================*/


/*==============================
    UPDATE PREDICTION
==============================*/

function updatePrediction(data){

    // Prediction
    predictionText.textContent = data.prediction;
    copyPredictionBtn.disabled = false;
    predictionText.classList.remove("animatePrediction");

    void predictionText.offsetWidth;

    predictionText.classList.add("animatePrediction");

    // Confidence
    confidenceText.textContent =
        data.confidence.toFixed(2) + "%";

    // Processing time
    processingTime.textContent =
        data.processing_time + " ms";

    // This is the exact 28×28 image used to create the model tensor.
    showModelPreview(data.processed_image);

    // Update sidebar
    buildPredictionList(data.top_predictions);

}


/*==============================
    BUILD SIDEBAR
==============================*/

function buildPredictionList(predictions){

    confidenceList.innerHTML = "";

    predictions.forEach((item,index)=>{

        let badge="";

        if(index===0){

            badge='<div class="rank gold">🥇</div>';

        }

        else if(index===1){

            badge='<div class="rank silver">🥈</div>';

        }

        else if(index===2){

            badge='<div class="rank bronze">🥉</div>';

        }

        else{

            badge=`<div class="rank default-rank">${index+1}</div>`;

        }

        const html=`

        <div class="prediction-item fade-in">

            <div class="prediction-header">

                <div class="prediction-left">

                    ${badge}

                    <div class="prediction-char">

                        ${item.char}

                    </div>

                </div>

                <div class="prediction-percent">

                    ${item.confidence.toFixed(2)}%

                </div>

            </div>

            <div class="progress">

                <div class="progress-fill"

                    style="width:0%">

                </div>

            </div>

        </div>

        `;

        confidenceList.insertAdjacentHTML(

            "beforeend",

            html

        );

    });

    animateBars(predictions);

}


/*==============================
    ANIMATE BARS
==============================*/

function animateBars(predictions){

    const bars=document.querySelectorAll(".progress-fill");

    bars.forEach((bar,index)=>{

        setTimeout(()=>{

            bar.style.width=

                predictions[index].confidence+"%";

        },100*index);

    });

}


/*==============================
    RESET RESULT
==============================*/

function resetPrediction(){

    predictionText.textContent="-";
    copyPredictionBtn.disabled = true;

    confidenceText.textContent="-";

    processingTime.textContent="-- ms";

    showModelPreview(createBlankModelPreview());

    confidenceList.innerHTML=`

    <div class="empty-sidebar">

        <i class="fa-solid fa-chart-column"></i>

        <p>

            Draw a character and click Predict
            to see confidence scores.

        </p>

    </div>

    `;

}


/*==============================
    INITIAL STATE
==============================*/

resetPrediction();


























