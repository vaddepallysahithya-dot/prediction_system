

const API_URL = "http://127.0.0.1:5000";

let uploadedImageFile = null;
let cnnModelTrained = false;
let uploadedDatasetId = null;

// ========================================
// UPLOAD IMAGE DATASET
// ========================================

async function uploadImageDataset() {

    const fileInput = document.getElementById("imageDataset");
    const status = document.getElementById("datasetStatus");

    if (!fileInput || !fileInput.files.length) {
        status.textContent = "Please select a ZIP dataset first.";
        return;
    }

    const file = fileInput.files[0];

    if (!file.name.toLowerCase().endsWith(".zip")) {
        status.textContent = "Please upload a ZIP file.";
        return;
    }

    const formData = new FormData();
    formData.append("dataset", file);

    status.textContent = "Uploading dataset...";

    try {

        const response = await fetch("/cnn/upload-dataset", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Upload failed");
        }

        uploadedDatasetId = result.dataset_id;
        cnnModelTrained = false;

        status.textContent = "Dataset uploaded successfully!";

        displayDatasetInformation(result);

        document.getElementById("trainingStatus").textContent =
            "Dataset ready for training.";

    } catch (error) {

        status.textContent = "Upload Error: " + error.message;

    }
}


// ========================================
// DISPLAY DATASET INFORMATION
// ========================================

function displayDatasetInformation(data) {

    const information = document.getElementById("datasetInformation");

    information.innerHTML = `
        <div class="dataset-details">
            <h3>Dataset Information</h3>

            <p><strong>Total Images:</strong> ${data.total_images}</p>

            <p><strong>Classes:</strong>
                ${data.classes.map(escapeHTML).join(", ")}
            </p>

        </div>
    `;
}


// ========================================
// TRAIN CNN MODEL
// ========================================

async function trainCNNModel() {

    const status = document.getElementById("trainingStatus");
    const performance = document.getElementById("cnnPerformance");

    if (!uploadedDatasetId) {
        status.textContent = "Please upload a dataset first.";
        return;
    }

    status.textContent = "Training CNN model. Please wait...";
    performance.innerHTML = "";

    try {

        const response = await fetch("/cnn/train", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                dataset_id: uploadedDatasetId
            })

        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Training failed");
        }

        cnnModelTrained = true;

        status.textContent = "CNN model trained successfully!";

        performance.innerHTML = `
            <div class="prediction-card">

                <h3>Model Performance</h3>

                <p>
                    Training Accuracy:
                    ${Number(result.training_accuracy).toFixed(2)}%
                </p>

                <p>
                    Validation Accuracy:
                    ${Number(result.validation_accuracy).toFixed(2)}%
                </p>

                <p>
                    Classes: ${result.classes.map(escapeHTML).join(", ")}
                </p>

            </div>
        `;

    } catch (error) {

        cnnModelTrained = false;
        status.textContent = "Training Error: " + error.message;

    }
}


// ========================================
// IMAGE PREVIEW
// ========================================

function previewImage() {

    const fileInput = document.getElementById("predictionImage");
    const preview = document.getElementById("imagePreview");
    const result = document.getElementById("predictionResult");

    if (!fileInput.files.length) {
        uploadedImageFile = null;
        preview.innerHTML = "";
        return;
    }

    const file = fileInput.files[0];

    if (!file.type.startsWith("image/")) {
        uploadedImageFile = null;
        preview.textContent = "Select a valid image.";
        return;
    }

    uploadedImageFile = file;

    const imageURL = URL.createObjectURL(file);

    preview.innerHTML = `
        <h3>Selected Image</h3>

        <img src="${imageURL}"
             alt="Selected image"
             style="width:250px;max-width:100%;border-radius:12px;">
    `;

    result.innerHTML = "";
}


// ========================================
// PREDICT IMAGE
// ========================================

async function predictImage() {

    const status = document.getElementById("predictionStatus");
    const result = document.getElementById("predictionResult");

    if (!cnnModelTrained) {
        status.textContent = "Please train the CNN model first.";
        return;
    }

    if (!uploadedImageFile) {
        status.textContent = "Please select an image first.";
        return;
    }

    const formData = new FormData();
    formData.append("image", uploadedImageFile);

    status.textContent = "Analyzing image...";
    result.innerHTML = "";

    try {

        const response = await fetch("/cnn/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        status.textContent = "Prediction successful!";

        result.innerHTML = `
            <div class="prediction-card">

                <h2>Prediction Result</h2>

                <h3>Predicted Class:
                    ${escapeHTML(data.predicted_class)}
                </h3>

                <h3>Confidence:
                    ${Number(data.confidence).toFixed(2)}%
                </h3>

            </div>
        `;

    } catch (error) {

        status.textContent = "Error: " + error.message;

    }
}


// ========================================
// SAFE HTML
// ========================================

function escapeHTML(value) {

    return String(value).replace(/[&<>"']/g, character => {

        const entities = {
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;",
            "'": "&#39;"
        };

        return entities[character];

    });

}
