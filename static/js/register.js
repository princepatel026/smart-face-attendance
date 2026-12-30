const capturedImages = [];
let stream = null;

const video = document.getElementById("video");
const placeholder = document.getElementById("camera-placeholder");
const startBtn = document.getElementById("start-camera");
const captureOneBtn = document.getElementById("capture-one");
const captureBurstBtn = document.getElementById("capture-burst");
const stopBtn = document.getElementById("stop-camera");
const fileInput = document.getElementById("photo-upload");
const thumbsEl = document.getElementById("thumbs");
const sampleCountEl = document.getElementById("sample-count");
const clearSamplesBtn = document.getElementById("clear-samples");
const form = document.getElementById("register-form");
const submitBtn = document.getElementById("submit-btn");

function updateThumbs() {
    sampleCountEl.textContent = capturedImages.length;
    thumbsEl.innerHTML = "";
    capturedImages.forEach((src, idx) => {
        const div = document.createElement("div");
        div.className = "thumb";
        const img = document.createElement("img");
        img.src = src;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = "×";
        btn.title = "Remove";
        btn.onclick = () => {
            capturedImages.splice(idx, 1);
            updateThumbs();
        };
        div.appendChild(img);
        div.appendChild(btn);
        thumbsEl.appendChild(div);
    });
}

function grabFrame() {
    if (!video || !video.videoWidth) return null;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    return canvas.toDataURL("image/jpeg", 0.9);
}

startBtn?.addEventListener("click", async () => {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
        video.srcObject = stream;
        video.style.display = "block";
        placeholder.style.display = "none";
        captureOneBtn.disabled = false;
        captureBurstBtn.disabled = false;
        stopBtn.disabled = false;
        startBtn.disabled = true;
    } catch (err) {
        showToast("Could not access webcam. You can upload photos instead.", "error");
    }
});

stopBtn?.addEventListener("click", () => {
    if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
    }
    video.srcObject = null;
    video.style.display = "none";
    placeholder.style.display = "block";
    captureOneBtn.disabled = true;
    captureBurstBtn.disabled = true;
    stopBtn.disabled = true;
    startBtn.disabled = false;
});

captureOneBtn?.addEventListener("click", () => {
    const frame = grabFrame();
    if (frame) {
        capturedImages.push(frame);
        updateThumbs();
        showToast(`Captured sample #${capturedImages.length}`, "info", 1500);
    }
});

captureBurstBtn?.addEventListener("click", () => {
    if (!stream) return;
    captureBurstBtn.disabled = true;
    let count = 0;
    const total = 8;
    const timer = setInterval(() => {
        const frame = grabFrame();
        if (frame) {
            capturedImages.push(frame);
            updateThumbs();
            count += 1;
        }
        if (count >= total || !stream) {
            clearInterval(timer);
            captureBurstBtn.disabled = !stream;
            showToast(`Captured ${count} face samples.`, "success");
        }
    }, 350);
});

fileInput?.addEventListener("change", (e) => {
    const files = Array.from(e.target.files || []);
    files.forEach((file) => {
        const reader = new FileReader();
        reader.onload = () => {
            if (typeof reader.result === "string") {
                capturedImages.push(reader.result);
                updateThumbs();
            }
        };
        reader.readAsDataURL(file);
    });
    fileInput.value = "";
});

clearSamplesBtn?.addEventListener("click", () => {
    capturedImages.length = 0;
    updateThumbs();
});

form?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (capturedImages.length === 0) {
        showToast("Please capture or upload at least one face photo.", "error");
        return;
    }

    const payload = {
        member_id: document.getElementById("member_id").value.trim(),
        name: document.getElementById("name").value.trim(),
        group_name: document.getElementById("group_name").value.trim() || "General",
        email: document.getElementById("email").value.trim(),
        images: capturedImages,
    };

    submitBtn.disabled = true;
    submitBtn.textContent = "Saving & Training...";

    try {
        const res = await fetch("/api/people/register", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
            showToast(data.error || "Registration failed.", "error", 5000);
            return;
        }

        showToast(
            `Registered ${data.name} (${data.saved_samples}/${data.submitted_images} valid face samples saved).`,
            "success",
            5000
        );
        form.reset();
        capturedImages.length = 0;
        updateThumbs();
    } catch (err) {
        showToast("Network error while registering person.", "error");
    } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Register Person & Train Model";
    }
});
