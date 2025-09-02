from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import re
import traceback
import nltk
import qrcode
from io import BytesIO
import base64
from transformers import pipeline
import uuid
from plagiarism_checker import check_document

# ------------------- NLTK Safe Download -------------------
for resource in ["punkt", "stopwords"]:
    try:
        nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
    except LookupError:
        nltk.download(resource, quiet=True)

# ------------------- Local Imports -------------------
from utils import extract_text
# from plagiarism_checker import check_duplicates_in_single_file
from citation_checker import check_citations
from exporter import PDFExporter

# ------------------- App Setup -------------------
app = Flask(__name__, static_folder="static", static_url_path="")
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
MOBILE_UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'mobile_uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MOBILE_UPLOAD_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'pdf', 'docx', 'txt'}

mobile_sessions = {}  # { session_id: filename }

# ------------------- Helpers -------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS
# import socket
# def get_local_ip():
#     s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
#     try:
#         s.connect(("8.8.8.8", 80))
#         ip = s.getsockname()[0]
#     except Exception:
#         ip = "127.0.0.1"
#     finally:
#         s.close()
#     return ip


def highlight_lines(text, lines):
    for line in sorted(lines, key=len, reverse=True):
        pattern = re.escape(line.strip())
        text = re.sub(pattern, f"<mark>{line.strip()}</mark>", text, flags=re.IGNORECASE)
    return text

# ------------------- Main Routes -------------------
@app.route("/")
def home():
    return app.send_static_file("index.html")
# global variable define cheyyali top lo
last_uploaded_text = {"text": ""}

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file and allowed_file(file.filename):
        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        extracted_text = extract_text(filepath)

        # ✅ Store last uploaded text for polling from laptop UI
        last_uploaded_text["text"] = extracted_text

        return jsonify({'filename': filename, 'extracted_text': extracted_text})

    return jsonify({'error': 'Invalid file format'}), 400

@app.route("/latest_upload")
def latest_upload():
    return jsonify(last_uploaded_text)

@app.route('/check_plagiarism', methods=['POST'])
def check_self_plagiarism():
    data = request.get_json()
    text = data.get('text')
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    try:
        # SBERT plagiarism checker
        result = check_document(text)

        highlighted_text = highlight_lines(text, [m["text_i"] for m in result.get("matches", [])])

        return jsonify({
            'highlighted_text': highlighted_text,
            'report_text': result.get("report_text", ""),
            'originality_score': result.get("originality_score", 100),
            'statistics': result.get("statistics", {}),
            'matches': result.get("matches", []),
            'clean_text': result.get("clean_text", text)
        })
    except Exception:
        return jsonify({'error': traceback.format_exc()}), 500

@app.route('/check_citation', methods=['POST'])
def check_citation():
    data = request.get_json()
    text = data.get('text')
    if not text:
        return jsonify({'error': 'No text provided'}), 400
    try:
        return jsonify({'citation_analysis': check_citations(text)})
    except Exception:
        return jsonify({'error': traceback.format_exc()}), 500

# ------------------- Paraphrasing -------------------
paraphraser = pipeline("text2text-generation", model="Vamsi/T5_Paraphrase_Paws")

def paraphrase_paragraphs(text, num_variations=2):
    results = []
    paragraphs = text.split("\n")
    for para in paragraphs:
        if not para.strip():
            continue
        outputs = paraphraser(para, num_return_sequences=num_variations, max_length=256)
        results.append([o['generated_text'] for o in outputs])
    return results

@app.route("/paraphrase", methods=["POST"])
def paraphrase_text():
    try:
        data = request.get_json()
        text = data.get("text", "")
        num_variations = int(data.get("num_variations", 2))  # default 2

        if not text.strip():
            return jsonify({"error": "No input text provided"}), 400

        result = paraphrase_paragraphs(text, num_variations=num_variations)

        # Flatten results for UI (list of variations)
        flat_results = []
        for para in result:
            flat_results.extend(para)

        return jsonify({"paraphrased_text": flat_results})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ------------------- PDF Export -------------------
@app.route('/export_pdf', methods=['POST'])
def export_pdf():
    data = request.get_json()
    paraphrased = data.get('paraphrased_text', '')
    try:
        exporter = PDFExporter()
        output_path = os.path.join(app.config['UPLOAD_FOLDER'], 'paraphrased_output.pdf')
        exporter.generate_report(paraphrased)
        exporter.export(output_path)
        if os.path.exists(output_path):
            return jsonify({'success': True, 'download_url': '/download_pdf'})
        else:
            return jsonify({'error': 'PDF export failed'}), 500
    except Exception:
        return jsonify({'error': traceback.format_exc()}), 500

@app.route('/download_pdf', methods=['GET'])
def download_pdf():
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'paraphrased_output.pdf')
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    return "❌ PDF file not found.", 404

@app.route('/health')
def health():
    return jsonify({'status': 'OK'})

import qrcode
import socket
from flask import Response

# helper to get local IP
def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = "127.0.0.1"
    finally:
        s.close()
    return ip


@app.route("/mobile_upload", methods=["GET"])
def mobile_upload_ui():
    return """
    <html>
    <head><title>Mobile Upload</title></head>
    <body style="font-family: Arial, sans-serif;">
      <h2>📂 Upload File from Mobile</h2>
      <form action="/upload" method="post" enctype="multipart/form-data">
          <input type="file" name="file" />
          <input type="submit" value="Upload" />
      </form>
    </body>
    </html>
    """


@app.route("/mobile_qr")
def mobile_qr():
    ip = get_local_ip()
    url = f"http://{ip}:5000/mobile_upload"
    qr = qrcode.make(url)

    buf = BytesIO()
    qr.save(buf, format="PNG")
    buf.seek(0)

    return Response(buf, mimetype="image/png")


# ------------------- Run App -------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

