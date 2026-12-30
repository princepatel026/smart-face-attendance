const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const placeholder = document.getElementById("camera-placeholder");
const startBtn = document.getElementById("start-scan");
const stopBtn = document.getElementById("stop-scan");
const uploadInput = document.getElementById("recognize-upload");
const uploadPreview = document.getElementById("upload-preview");
const scanStatus = document.getElementById("scan-status");
const todayBody = document.getElementById("today-attendance-body");

let stream = null;
let scanTimer = null;
let inFlight = false;
const notifiedToday = new Set();

function renderTodayTable(records) {
    if (!todayBody) return;
    if (!records || records.length === 0) {
        todayBody.innerHTML = '<tr><td colspan="4" class="empty-state">No attendance marked today yet.</td></tr>';
        return;
    }
    todayBody.innerHTML = records
        .map(
            (r) => `
        <tr>
            <td><strong>${escapeHtml(r.member_id)}</strong></td>
            <td>${escapeHtml(r.name)}</td>
            <td>${escapeHtml(r.time)}</td>
            <td><span class="badge badge-success">${escapeHtml(r.status)}</span></td>
        </tr>`
        )
        .join("");
}

function drawDetections(detections, frameSize) {
    if (!overlay || !frameSize) return;
    overlay.width = frameSize.w;
    overlay.height = frameSize.h;
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);

    detections.forEach((det) => {
        const { x, y, w, h } = det.box;
        const color = det.recognized ? "#10b981" : "#ef4444";
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, w, h);

        let label = "Unknown";
        if (det.recognized && det.person) {
            label = `${det.person.name} (${det.confidence_pct}%)`;
            if (det.attendance && det.attendance.already_marked) {
                label += " • Marked";
            }
        }

        ctx.font = "bold 14px Segoe UI, sans-serif";
        const textWidth = ctx.measureText(label).width;
        const labelY = Math.max(0, y - 24);
        ctx.fillStyle = color;
        ctx.fillRect(x, labelY, textWidth + 12, 24);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(label, x + 6, labelY + 16);
    });
}

function handleDetections(data) {
    if (!data.model_trained) {
        scanStatus.textContent = data.message || "Model not trained yet.";
        return;
    }
    drawDetections(data.detections || [], data.frame_size);
    renderTodayTable(data.today_attendance);

    (data.detections || []).forEach((det) => {
        if (det.recognized && det.person && det.attendance) {
            const key = `${det.person.id}-${det.attendance.date}`;
            if (!det.attendance.already_marked && !notifiedToday.has(key)) {
                notifiedToday.add(key);
                showToast(
                    `Marked ${det.person.name} (${det.person.member_id}) present at ${det.attendance.time}`,
                    "success",
                    4500
                );
            }
        }
    });

    const count = (data.detections || []).length;
    const matched = (data.detections || []).filter((d) => d.recognized).length;
    scanStatus.textContent =
        count === 0
            ? "Scanning... no face detected."
            : `Detected ${count} face(s), recognized ${matched}.`;
}

async function scanWebcamFrame() {
    if (inFlight || !stream || !video.videoWidth) return;
    inFlight = true;
    try {
        const canvas = document.createElement("canvas");
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
        const dataUrl = canvas.toDataURL("image/jpeg", 0.8);

        const res = await fetch("/api/recognize", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image: dataUrl }),
        });
        const data = await res.json();
        if (res.ok) {
            handleDetections(data);
        }
    } catch (err) {
        scanStatus.textContent = "Error communicating with recognition server.";
    } finally {
        inFlight = false;
    }
}

startBtn?.addEventListener("click", async () => {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
        uploadPreview.style.display = "none";
        video.srcObject = stream;
        video.style.display = "block";
        placeholder.style.display = "none";
        startBtn.disabled = true;
        stopBtn.disabled = false;
        scanStatus.textContent = "Live recognition started...";
        scanTimer = setInterval(scanWebcamFrame, 850);
    } catch (err) {
        showToast("Could not access webcam. Use 'Test with Photo' instead.", "error");
    }
});

stopBtn?.addEventListener("click", () => {
    if (scanTimer) {
        clearInterval(scanTimer);
        scanTimer = null;
    }
    if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
    }
    video.srcObject = null;
    video.style.display = "none";
    placeholder.style.display = "block";
    overlay.getContext("2d").clearRect(0, 0, overlay.width, overlay.height);
    startBtn.disabled = false;
    stopBtn.disabled = true;
    scanStatus.textContent = "Scanner stopped.";
});

uploadInput?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    // Stop live scan if running
    if (stream) {
        stopBtn.click();
    }

    const previewUrl = URL.createObjectURL(file);
    uploadPreview.src = previewUrl;
    uploadPreview.style.display = "block";
    video.style.display = "none";
    placeholder.style.display = "none";
    scanStatus.textContent = "Analyzing uploaded photo...";

    const formData = new FormData();
    formData.append("image", file);

    try {
        const res = await fetch("/api/recognize", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) {
            showToast(data.error || "Recognition failed.", "error");
            return;
        }
        handleDetections(data);
    } catch (err) {
        showToast("Error uploading photo for recognition.", "error");
    } finally {
        uploadInput.value = "";
    }
});
