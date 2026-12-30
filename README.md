# Smart Face Recognition Attendance System

A universal, self-contained web application built with **Flask**, **SQLite**, and **OpenCV (LBPH)** for any organization, team, office, school, gym, or event. Capture and register anyone's face, store face data in a database, recognize people automatically, mark attendance with date and time, and generate monthly attendance reports.

## Features
- **Capture & Register Faces**: Capture single or burst (8x) webcam samples directly in the browser, or upload multiple photos with a custom ID/Code, Name, Group/Team, and optional Email.
- **Database Storage for Face Data**: Profiles (`people`), normalized grayscale face crops (`BLOB`), the trained LBPH recognizer model (`BLOB`), and attendance records are all stored in SQLite (`data/attendance.db`).
- **Automatic Face Recognition**: Real-time webcam scanning (with live bounding box overlay) and photo upload testing fallback.
- **Attendance with Date & Time**: Automatically records each recognized person's date, exact time, confidence score, and status (duplicate-protected per person per day).
- **Monthly Attendance Reports**: Filter by month, year, and group; inspect KPIs, summary status badges, and a full day-by-day matrix; export as **CSV** or **Print / Save PDF**.

## Quick Start

```powershell
cd smart-face-attendance
.\run.ps1
```

Or manually:

```bash
cd smart-face-attendance
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5050** in your browser.
