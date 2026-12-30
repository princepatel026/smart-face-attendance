"""
Smart Face Recognition Attendance System - Flask Application.
Universal attendance system for any team, workplace, organization, or event.
"""

from __future__ import annotations

import csv
import io
import sqlite3
from datetime import datetime

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
)

import database as db
from face_engine import FaceEngine, decode_base64_image, decode_image_bytes, encode_gray_face

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload limit

db.init_db()
engine = FaceEngine()


# ---------------------------------------------------------------------------
# Page routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    stats = db.get_dashboard_stats()
    return render_template("index.html", stats=stats, active_page="dashboard")


@app.route("/register")
def register_page():
    return render_template("register.html", active_page="register")


@app.route("/recognize")
def recognize_page():
    model = db.get_model_metadata()
    today_records = db.get_today_attendance()
    return render_template(
        "recognize.html",
        model=model,
        today_records=today_records,
        active_page="recognize",
    )


@app.route("/people")
def people_page():
    people = db.list_people()
    model = db.get_model_metadata()
    return render_template(
        "people.html",
        people=people,
        model=model,
        active_page="people",
    )


@app.route("/reports")
def reports_page():
    now = datetime.now()
    year = request.args.get("year", default=now.year, type=int)
    month = request.args.get("month", default=now.month, type=int)
    group_name = request.args.get("group", default="", type=str).strip()

    month = max(1, min(12, month))
    report = db.get_monthly_report(year, month, group_name)
    groups = db.list_groups()
    years = list(range(now.year - 2, now.year + 2))
    return render_template(
        "reports.html",
        report=report,
        groups=groups,
        years=years,
        active_page="reports",
    )


# ---------------------------------------------------------------------------
# API routes
# ---------------------------------------------------------------------------

@app.route("/api/stats")
def api_stats():
    return jsonify(db.get_dashboard_stats())


@app.route("/api/people", methods=["GET"])
def api_list_people():
    return jsonify({"people": db.list_people()})


@app.route("/api/people/register", methods=["POST"])
def api_register_person():
    """
    Register a person and store captured/uploaded face samples in SQLite.
    Accepts JSON: { member_id, name, group_name, email, images: [base64_data_url, ...] }
    """
    payload = request.get_json(silent=True) or {}
    member_id = str(payload.get("member_id", "")).strip()
    name = str(payload.get("name", "")).strip()
    group_name = str(payload.get("group_name", "General")).strip() or "General"
    email = str(payload.get("email", "")).strip()
    images = payload.get("images") or []

    if not member_id or not name:
        return jsonify({"error": "ID code and full name are required."}), 400

    if not images:
        return jsonify({"error": "Please capture or upload at least one face photo."}), 400

    valid_face_blobs: list[bytes] = []
    for data_url in images:
        bgr = decode_base64_image(str(data_url))
        if bgr is None:
            continue
        face_gray, _ = engine.extract_largest_face(bgr)
        if face_gray is not None:
            valid_face_blobs.append(encode_gray_face(face_gray))

    if not valid_face_blobs:
        return jsonify(
            {"error": "No clear face detected in the provided photos. Ensure good lighting and look at the camera."}
        ), 400

    try:
        person_id = db.create_person(member_id, name, group_name, email)
    except sqlite3.IntegrityError:
        return jsonify({"error": f"A person with ID '{member_id}' already exists."}), 409

    for blob in valid_face_blobs:
        db.add_face_sample(person_id, blob)

    train_result = engine.train()

    return jsonify(
        {
            "success": True,
            "person_id": person_id,
            "member_id": member_id,
            "name": name,
            "saved_samples": len(valid_face_blobs),
            "submitted_images": len(images),
            "training": train_result,
        }
    ), 201


@app.route("/api/people/<int:person_id>", methods=["DELETE"])
def api_delete_person(person_id: int):
    deleted = db.delete_person(person_id)
    if not deleted:
        return jsonify({"error": "Person not found."}), 404
    train_result = engine.train()
    return jsonify({"success": True, "training": train_result})


@app.route("/api/model/train", methods=["POST"])
def api_train_model():
    result = engine.train()
    return jsonify(result)


@app.route("/api/recognize", methods=["POST"])
def api_recognize():
    """
    Recognize faces from a webcam frame (JSON base64) or uploaded image file.
    Automatically marks attendance for recognized people.
    """
    bgr = None
    if request.content_type and "multipart/form-data" in request.content_type:
        file = request.files.get("image")
        if file:
            bgr = decode_image_bytes(file.read())
    else:
        payload = request.get_json(silent=True) or {}
        bgr = decode_base64_image(str(payload.get("image", "")))

    if bgr is None:
        return jsonify({"error": "Invalid or missing image data."}), 400

    if not engine.is_trained:
        return jsonify(
            {
                "detections": [],
                "model_trained": False,
                "message": "No face model trained yet. Register at least one person first.",
            }
        )

    h, w = bgr.shape[:2]
    detections = engine.recognize(bgr)

    enriched = []
    for det in detections:
        item = dict(det)
        if det["recognized"] and det["person_id"] is not None:
            person = db.get_person(det["person_id"])
            if person:
                att = db.mark_attendance(
                    person_id=person["id"],
                    confidence=det["confidence_pct"],
                    status="Present",
                )
                item["person"] = {
                    "id": person["id"],
                    "member_id": person["member_id"],
                    "name": person["name"],
                    "group_name": person["group_name"],
                }
                item["attendance"] = att
            else:
                item["recognized"] = False
        enriched.append(item)

    return jsonify(
        {
            "model_trained": True,
            "frame_size": {"w": w, "h": h},
            "detections": enriched,
            "today_attendance": db.get_today_attendance(),
        }
    )


@app.route("/api/attendance/today")
def api_today_attendance():
    return jsonify({"records": db.get_today_attendance()})


@app.route("/api/reports/monthly")
def api_monthly_report():
    now = datetime.now()
    year = request.args.get("year", default=now.year, type=int)
    month = max(1, min(12, request.args.get("month", default=now.month, type=int)))
    group_name = request.args.get("group", default="", type=str).strip()
    return jsonify(db.get_monthly_report(year, month, group_name))


@app.route("/api/reports/monthly/csv")
def api_monthly_report_csv():
    now = datetime.now()
    year = request.args.get("year", default=now.year, type=int)
    month = max(1, min(12, request.args.get("month", default=now.month, type=int)))
    group_name = request.args.get("group", default="", type=str).strip()

    report = db.get_monthly_report(year, month, group_name)
    output = io.StringIO()
    writer = csv.writer(output)

    day_headers = [f"{d:02d}" for d in range(1, report["days_in_month"] + 1)]
    writer.writerow(
        ["ID", "Name", "Group", "Present Days", "Absent Days", "Attendance %"]
        + day_headers
    )
    for row in report["rows"]:
        writer.writerow(
            [
                row["member_id"],
                row["name"],
                row["group_name"],
                row["present_days"],
                row["absent_days"],
                f"{row['percentage']:.1f}%",
            ]
            + [row["days"][d] for d in range(1, report["days_in_month"] + 1)]
        )

    filename = f"attendance_report_{year}_{month:02d}"
    if group_name:
        safe_group = "".join(c for c in group_name if c.isalnum() or c in ("-", "_"))
        filename += f"_{safe_group}"
    filename += ".csv"

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)
