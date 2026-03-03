const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const loadingDiv = document.getElementById('loading');
const resultContainer = document.getElementById('result-container');
const resetBtn = document.getElementById('reset-btn');

// Drag and Drop
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        handleFile(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (!file.type.includes('audio') && !file.name.endsWith('.wav')) {
        alert('Please upload a valid .wav audio file.');
        return;
    }

    // UI Updates
    dropZone.classList.add('hidden');
    loadingDiv.classList.remove('hidden');

    const formData = new FormData();
    formData.append('file', file);

    fetch('/predict', {
        method: 'POST',
        body: formData
    })
        .then(response => response.json())
        .then(data => {
            loadingDiv.classList.add('hidden');
            if (data.error) {
                alert(data.error);
                dropZone.classList.remove('hidden');
                return;
            }
            showResults(data);
        })
        .catch(error => {
            console.error('Error:', error);
            loadingDiv.classList.add('hidden');
            dropZone.classList.remove('hidden');
            alert('An error occurred during analysis.');
        });
}

function showResults(data) {
    resultContainer.classList.remove('hidden');

    // Update Main Prediction
    document.getElementById('prediction-text').innerText = data.prediction;
    document.getElementById('confidence-badge').innerText = `${data.confidence}% Confidence`;

    // Color code confidence
    const badge = document.getElementById('confidence-badge');
    if (data.confidence > 80) {
        badge.style.color = 'var(--success-color)';
        badge.style.background = 'rgba(16, 185, 129, 0.2)';
    } else if (data.confidence > 50) {
        badge.style.color = '#fbbf24'; // Amber
        badge.style.background = 'rgba(251, 191, 36, 0.2)';
    } else {
        badge.style.color = '#ef4444'; // Red
        badge.style.background = 'rgba(239, 68, 68, 0.2)';
    }

}

resetBtn.addEventListener('click', () => {
    resultContainer.classList.add('hidden');
    dropZone.classList.remove('hidden');
    fileInput.value = '';
});
