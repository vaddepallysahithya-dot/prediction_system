const API_URL = "http://127.0.0.1:5000";

let datasetColumns = []; let uploadedDatasetId = null; let trainedModelId = null;

// ===================================== // 1. UPLOAD CSV DATASET // =====================================

async function uploadDataset() {

const fileInput = document.getElementById("dataset");
const status = document.getElementById("uploadStatus");
const uploadBtn = document.getElementById("uploadBtn");

if (!fileInput.files.length) {
    status.textContent = "Please select a CSV file first.";
    return;
}

const file = fileInput.files[0];

if (!file.name.toLowerCase().endsWith(".csv")) {
    status.textContent = "Please upload a CSV file.";
    return;
}

const formData = new FormData();
formData.append("dataset", file);

status.textContent = "Uploading dataset...";

uploadBtn.disabled = true;

try {

    const response = await fetch(`${API_URL}/upload-dataset`, {
        method: "POST",
        body: formData
    });

    const result = await response.json();

    if (!response.ok) {
        throw new Error(result.error || "Upload failed.");
    }

    datasetColumns = result.columns;
    uploadedDatasetId = result.dataset_id;
    trainedModelId = null;

    status.textContent = "Dataset uploaded successfully!";

    displayDataset(result);
    displayTargetColumns(result.columns);
    displayFeatureColumns(result.columns);

    document.getElementById("modelPerformance").innerHTML = "";

    document.getElementById("predictionInputs").innerHTML =
        "<p>Train a model to generate prediction fields.</p>";

    document.getElementById("predictionResult").textContent = "";

}

catch (error) {

    console.error(error);
    status.textContent = "Upload Error: " + error.message;

}

finally {

    uploadBtn.disabled = false;

}


}

// ===================================== // 2. DISPLAY DATASET // =====================================

function displayDataset(data) {

const preview = document.getElementById("datasetPreview");
const info = document.getElementById("datasetInfo");

info.innerHTML = `
    <p><strong>Total Rows:</strong> ${data.rows}</p>
    <p><strong>Total Columns:</strong> ${data.columns.length}</p>
`;

let table = "<table><thead><tr>";

data.columns.forEach(column => {
    table += `<th>${escapeHTML(column)}</th>`;
});

table += "</tr></thead><tbody>";

data.preview.forEach(row => {

    table += "<tr>";

    data.columns.forEach(column => {
        table += `<td>${escapeHTML(row[column] ?? "")}</td>`;
    });

    table += "</tr>";

});

table += "</tbody></table>";

preview.innerHTML = table;


}

// ===================================== // 3. TARGET COLUMN // =====================================

function displayTargetColumns(columns) {

const target = document.getElementById("targetColumn");

target.innerHTML = '<option value="">Select Target Column</option>';

columns.forEach(column => {

    const option = document.createElement("option");

    option.value = column;
    option.textContent = column;

    target.appendChild(option);

});


}

// ===================================== // 4. INDEPENDENT VARIABLES // =====================================

function displayFeatureColumns(columns) {

const container = document.getElementById("featureColumns");

container.innerHTML = "";

columns.forEach(column => {

    const div = document.createElement("div");

    div.className = "feature-option";

    const checkbox = document.createElement("input");

    checkbox.type = "checkbox";
    checkbox.className = "feature-checkbox";
    checkbox.value = column;
    checkbox.checked = true;

    const label = document.createElement("label");

    label.textContent = column;

    div.appendChild(checkbox);
    div.appendChild(label);

    container.appendChild(div);

});


}

// ===================================== // 5. SELECTED FEATURES // =====================================

function getSelectedFeatures() {

const checkboxes = document.querySelectorAll(
    ".feature-checkbox:checked"
);

return Array.from(checkboxes).map(box => box.value);


}

// ===================================== // 6. ESCAPE HTML // =====================================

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

// ===================================== // 7. TRAIN MACHINE LEARNING MODEL // =====================================

async function trainModel() {

const target = document.getElementById("targetColumn").value;

const features = getSelectedFeatures();

const modelType = document.getElementById("modelType").value;

const algorithm = document.getElementById("algorithm").value;

const status = document.getElementById("trainingStatus");

if (!uploadedDatasetId) {
    status.textContent = "Please upload a dataset first.";
    return;
}

if (!target) {
    status.textContent = "Please select a target column.";
    return;
}

if (features.length === 0 || features.includes(target)) {
    status.textContent = "Select valid independent columns, excluding the target.";
    return;
}

status.textContent = "Training model... Please wait.";

try {

    const response = await fetch(`${API_URL}/train-model`, {

        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify({

            dataset_id: uploadedDatasetId,
            target: target,
            features: features,
            algorithm: algorithm,
            model_type: modelType

        })

    });

    const result = await response.json();

    if (!response.ok) {
        throw new Error(result.error || "Training failed.");
    }

    trainedModelId = result.model_id;

    status.textContent = "Model trained successfully!";

    document.getElementById("modelPerformance").innerHTML = `
        <h3>Model Performance</h3>
        <pre>${escapeHTML(JSON.stringify(result.metrics, null, 2))}</pre>
    `;

    createPredictionInputs(features);

}

catch (error) {

    console.error("Training error:", error);

    status.textContent = "Training Error: " + error.message;

}


}

// ===================================== // 8. CREATE PREDICTION INPUTS // =====================================

function createPredictionInputs(features) {

const container = document.getElementById("predictionInputs");

container.innerHTML = "";

features.forEach(feature => {

    const div = document.createElement("div");

    div.className = "form-group";

    const label = document.createElement("label");

    label.textContent = feature;

    const input = document.createElement("input");

    input.type = "text";
    input.className = "prediction-input";
    input.dataset.feature = feature;
    input.placeholder = "Enter " + feature;

    div.appendChild(label);
    div.appendChild(input);

    container.appendChild(div);

});


}

// ===================================== // 9. PREDICT NEW VALUE // =====================================

async function predictValue() {

const resultBox = document.getElementById("predictionResult");

if (!trainedModelId) {

    resultBox.textContent = "Please train a model first.";

    return;

}

const inputs = document.querySelectorAll(".prediction-input");

const values = {};

for (const input of inputs) {

    const value = input.value.trim();

    if (!value) {

        resultBox.textContent =
            "Please enter a value for " + input.dataset.feature;

        return;

    }

    values[input.dataset.feature] = value;

}

resultBox.textContent = "Predicting...";

try {

    const response = await fetch(`${API_URL}/predict-value`, {

        method: "POST",

        headers: {
            "Content-Type": "application/json"
        },

        body: JSON.stringify({

            model_id: trainedModelId,
            values: values

        })

    });

    const result = await response.json();

    if (!response.ok) {
        throw new Error(result.error || "Prediction failed.");
    }

    resultBox.innerHTML = `
        <h2>Prediction Result</h2>
        <h3>${escapeHTML(result.target)}</h3>
        <h1>${escapeHTML(result.prediction)}</h1>
    `;

}

catch (error) {

    console.error("Prediction error:", error);

    resultBox.textContent = "Prediction Error: " + error.message;

}


}