document.getElementById('ai-form').addEventListener('submit', async function (event) {
    event.preventDefault();
    const imageFile = document.getElementById('user-image').files[0];
    const userText = document.getElementById('user-text').value;
    const outputContainer = document.getElementById('output-container');
    const skinToneDiv = document.getElementById('user-skin-tone');

    // Premium UI Loading State
    outputContainer.innerHTML = "<p class='loading'>Running AI Dermatological Analysis...</p>";

    const formData = new FormData();
    formData.append('image', imageFile);
    formData.append('preferences', userText);

    try {
        const response = await fetch('http://127.0.0.1:8000/api/recommend', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        outputContainer.innerHTML = "";

        if (data.status === "error") {
            outputContainer.innerHTML = `<p style="color: red;">Backend Error: ${data.message}</p>`;
            return;
        }

        // V3.0 Data Extraction (Hex + Monk + Texture)
        const userHex = data.extracted_features.detected_skin_tone_hex;
        const monkLevel = data.extracted_features.monk_scale_level;
        const texture = data.extracted_features.texture_analysis;

        // Display the Advanced Diagnostics Banner
        skinToneDiv.style.display = "block";
        skinToneDiv.style.backgroundColor = userHex;
        skinToneDiv.innerHTML = `Tone: ${userHex} (${monkLevel}) | Texture: ${texture}`;

        // Auto-adjust text color based on background brightness
        skinToneDiv.style.color = (parseInt(userHex.substring(1), 16) > 0xffffff / 2) ? '#000' : '#fff';

        // Render V3 Routine Sequence
        if (!data.routine || data.routine.length === 0) {
            outputContainer.innerHTML = "<p>No routine generated. Try broadening your preferences.</p>";
            return;
        }

        data.routine.forEach(item => {
            const card = document.createElement('div');
            card.className = 'card';

            // We removed the big color swatch because skincare doesn't need a color match.
            card.innerHTML = `
                <div class="mst-badge" style="background-color: var(--primary); color: white;">${item.step}</div>
                <h3>${item.brand}</h3>
                <p>${item.product_name}</p>
                <div class="price">${item.price}</div>
            `;
            outputContainer.appendChild(card);
        });

    } catch (error) {
        // Honest Error Reporting
        console.error("JavaScript Error:", error);
        outputContainer.innerHTML = `<p style="color:red; font-weight:bold;">Frontend Error: ${error.message}. Open F12 Console for details.</p>`;
    }
});
function uploadImage() {
    document.getElementById("fileInput").click();
}

const fileInput = document.getElementById("fileInput");
const previewImage = document.getElementById("previewImage");
const fileName = document.getElementById("fileName");

fileInput.addEventListener("change", function () {
    const file = this.files[0];

    if (file) {
        fileName.innerText = "Selected: " + file.name;

        const reader = new FileReader();

        reader.onload = function (e) {
            previewImage.src = e.target.result;
            previewImage.style.display = "block";
        };

        reader.readAsDataURL(file);
    }
});