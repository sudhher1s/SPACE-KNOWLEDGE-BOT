"""
Web UI — Flask-based interface for AI Launch Integration Advisor
Run: python app.py → http://localhost:5000
"""

import logging
import sys
import os
from flask import Flask, render_template_string, request, jsonify
from rag_pipeline import RAGPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Initialize pipeline once at startup
pipeline = None


def get_pipeline():
    global pipeline
    if pipeline is None:
        pipeline = RAGPipeline(top_k=5)
    return pipeline


HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Launch Integration Advisor</title>
    <meta name="description" content="RAG-based Decision Intelligence System for Small Satellite Missions — powered by NASA documentation and Gemini 2.5 Flash">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
    <style>
        *, *::before, *::after {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        :root {
            --bg-primary: #0a0e1a;
            --bg-secondary: #111827;
            --bg-card: rgba(17, 24, 39, 0.7);
            --bg-input: rgba(15, 23, 42, 0.8);
            --border: rgba(99, 102, 241, 0.2);
            --border-focus: rgba(99, 102, 241, 0.6);
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent: #6366f1;
            --accent-glow: rgba(99, 102, 241, 0.3);
            --accent-2: #8b5cf6;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
            --gradient-1: linear-gradient(135deg, #6366f1, #8b5cf6, #a78bfa);
            --gradient-2: linear-gradient(135deg, #0ea5e9, #6366f1);
            --glass: rgba(255, 255, 255, 0.03);
        }

        body {
            font-family: 'Inter', -apple-system, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            overflow-x: hidden;
        }

        /* Animated background */
        .bg-grid {
            position: fixed;
            top: 0; left: 0;
            width: 100%; height: 100%;
            background-image:
                radial-gradient(circle at 20% 50%, rgba(99, 102, 241, 0.08) 0%, transparent 50%),
                radial-gradient(circle at 80% 20%, rgba(139, 92, 246, 0.06) 0%, transparent 50%),
                radial-gradient(circle at 50% 80%, rgba(14, 165, 233, 0.05) 0%, transparent 50%);
            pointer-events: none;
            z-index: 0;
        }

        .bg-grid::after {
            content: '';
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 100%;
            background-image:
                linear-gradient(rgba(99, 102, 241, 0.03) 1px, transparent 1px),
                linear-gradient(90deg, rgba(99, 102, 241, 0.03) 1px, transparent 1px);
            background-size: 60px 60px;
        }

        .container {
            position: relative;
            z-index: 1;
            max-width: 1200px;
            margin: 0 auto;
            padding: 2rem 1.5rem;
        }

        /* Header */
        .header {
            text-align: center;
            margin-bottom: 3rem;
            animation: fadeInDown 0.8s ease;
        }

        .header-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.5rem;
            padding: 0.4rem 1rem;
            background: var(--glass);
            border: 1px solid var(--border);
            border-radius: 50px;
            font-size: 0.75rem;
            font-weight: 500;
            color: var(--accent);
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-bottom: 1.5rem;
        }

        .header-badge .pulse {
            width: 8px; height: 8px;
            background: var(--success);
            border-radius: 50%;
            animation: pulse 2s infinite;
        }

        h1 {
            font-size: 2.5rem;
            font-weight: 800;
            background: var(--gradient-1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
            line-height: 1.2;
            margin-bottom: 0.75rem;
        }

        .subtitle {
            font-size: 1.05rem;
            color: var(--text-secondary);
            font-weight: 400;
            max-width: 600px;
            margin: 0 auto;
        }

        /* Stats */
        .stats-bar {
            display: flex;
            justify-content: center;
            gap: 2rem;
            margin-top: 1.5rem;
            flex-wrap: wrap;
        }

        .stat {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.8rem;
            color: var(--text-muted);
        }

        .stat-value {
            color: var(--text-primary);
            font-weight: 600;
            font-family: 'JetBrains Mono', monospace;
        }

        /* Main layout */
        .main-grid {
            display: grid;
            grid-template-columns: 1fr 1.2fr;
            gap: 2rem;
            align-items: start;
        }

        @media (max-width: 900px) {
            .main-grid { grid-template-columns: 1fr; }
            h1 { font-size: 1.8rem; }
        }

        /* Card */
        .card {
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 2rem;
            backdrop-filter: blur(20px);
            transition: border-color 0.3s;
        }

        .card:hover {
            border-color: rgba(99, 102, 241, 0.35);
        }

        .card-title {
            display: flex;
            align-items: center;
            gap: 0.6rem;
            font-size: 1.1rem;
            font-weight: 700;
            margin-bottom: 1.5rem;
            color: var(--text-primary);
        }

        .card-title .icon {
            width: 32px; height: 32px;
            display: flex; align-items: center; justify-content: center;
            background: var(--accent-glow);
            border-radius: 8px;
            font-size: 1rem;
        }

        /* Form */
        .form-group {
            margin-bottom: 1.25rem;
        }

        .form-group label {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.8rem;
            font-weight: 600;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.5rem;
        }

        .form-group label .num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 20px; height: 20px;
            background: var(--accent);
            border-radius: 5px;
            font-size: 0.65rem;
            color: white;
            font-weight: 700;
        }

        input, select {
            width: 100%;
            padding: 0.75rem 1rem;
            background: var(--bg-input);
            border: 1px solid var(--border);
            border-radius: 10px;
            color: var(--text-primary);
            font-family: 'Inter', sans-serif;
            font-size: 0.9rem;
            transition: all 0.25s;
            outline: none;
        }

        input:focus, select:focus {
            border-color: var(--border-focus);
            box-shadow: 0 0 0 3px var(--accent-glow);
        }

        input::placeholder {
            color: var(--text-muted);
        }

        select {
            cursor: pointer;
            appearance: none;
            background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 12 12'%3E%3Cpath fill='%2394a3b8' d='M6 8L1 3h10z'/%3E%3C/svg%3E");
            background-repeat: no-repeat;
            background-position: right 1rem center;
            padding-right: 2.5rem;
        }

        select option {
            background: var(--bg-secondary);
            color: var(--text-primary);
        }

        /* Button */
        .btn-submit {
            width: 100%;
            padding: 0.9rem;
            background: var(--gradient-1);
            border: none;
            border-radius: 12px;
            color: white;
            font-family: 'Inter', sans-serif;
            font-size: 1rem;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.3s;
            position: relative;
            overflow: hidden;
            margin-top: 0.5rem;
        }

        .btn-submit:hover:not(:disabled) {
            transform: translateY(-2px);
            box-shadow: 0 8px 30px var(--accent-glow);
        }

        .btn-submit:active:not(:disabled) {
            transform: translateY(0);
        }

        .btn-submit:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }

        .btn-submit .spinner {
            display: none;
            width: 20px; height: 20px;
            border: 2px solid rgba(255,255,255,0.3);
            border-top-color: white;
            border-radius: 50%;
            animation: spin 0.8s linear infinite;
            margin-right: 0.5rem;
        }

        .btn-submit.loading .spinner { display: inline-block; }
        .btn-submit.loading .btn-text { display: none; }
        .btn-submit.loading .btn-loading-text { display: inline; }
        .btn-submit .btn-loading-text { display: none; }

        /* Result panel */
        .result-panel {
            min-height: 500px;
            display: flex;
            flex-direction: column;
        }

        .result-placeholder {
            flex: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            color: var(--text-muted);
            padding: 3rem 2rem;
        }

        .result-placeholder .rocket {
            font-size: 3rem;
            margin-bottom: 1rem;
            opacity: 0.5;
            animation: float 3s ease-in-out infinite;
        }

        .result-placeholder p {
            font-size: 0.9rem;
            max-width: 280px;
            line-height: 1.5;
        }

        .result-content {
            display: none;
            font-size: 0.9rem;
            line-height: 1.7;
            color: var(--text-secondary);
        }

        .result-content.visible { display: block; }

        .result-content h1, .result-content h2, .result-content h3 {
            color: var(--text-primary);
            margin-top: 1.2rem;
            margin-bottom: 0.5rem;
            font-weight: 700;
            background: none;
            -webkit-text-fill-color: var(--text-primary);
        }

        .result-content h1 { font-size: 1.2rem; }
        .result-content h2 { font-size: 1.05rem; color: var(--accent); -webkit-text-fill-color: var(--accent); }
        .result-content h3 { font-size: 0.95rem; }

        .result-content ul, .result-content ol {
            padding-left: 1.2rem;
            margin: 0.5rem 0;
        }

        .result-content li { margin: 0.3rem 0; }

        .result-content strong {
            color: var(--text-primary);
            font-weight: 600;
        }

        .result-content p { margin: 0.5rem 0; }

        .result-content code {
            background: rgba(99, 102, 241, 0.1);
            padding: 0.15rem 0.4rem;
            border-radius: 4px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.82rem;
            color: var(--accent);
        }

        .result-meta {
            display: none;
            margin-top: 1rem;
            padding-top: 1rem;
            border-top: 1px solid var(--border);
            font-size: 0.75rem;
            color: var(--text-muted);
        }

        .result-meta.visible { display: flex; gap: 1.5rem; flex-wrap: wrap; }

        /* Loading state */
        .loading-state {
            display: none;
            flex: 1;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            text-align: center;
            padding: 3rem;
        }

        .loading-state.visible { display: flex; }

        .loading-orbit {
            width: 80px; height: 80px;
            position: relative;
            margin-bottom: 1.5rem;
        }

        .loading-orbit .core {
            position: absolute;
            top: 50%; left: 50%;
            transform: translate(-50%, -50%);
            width: 16px; height: 16px;
            background: var(--accent);
            border-radius: 50%;
            box-shadow: 0 0 20px var(--accent-glow);
        }

        .loading-orbit .ring {
            position: absolute;
            top: 0; left: 0;
            width: 100%; height: 100%;
            border: 2px solid transparent;
            border-top-color: var(--accent);
            border-radius: 50%;
            animation: spin 1.5s linear infinite;
        }

        .loading-orbit .ring:nth-child(2) {
            width: 60px; height: 60px;
            top: 10px; left: 10px;
            border-top-color: var(--accent-2);
            animation-duration: 1s;
            animation-direction: reverse;
        }

        .loading-text {
            color: var(--text-secondary);
            font-size: 0.9rem;
            font-weight: 500;
        }

        .loading-sub {
            color: var(--text-muted);
            font-size: 0.78rem;
            margin-top: 0.3rem;
        }

        /* Footer */
        .footer {
            text-align: center;
            margin-top: 3rem;
            padding: 1.5rem;
            color: var(--text-muted);
            font-size: 0.75rem;
            border-top: 1px solid rgba(99, 102, 241, 0.1);
        }

        .footer a {
            color: var(--accent);
            text-decoration: none;
        }

        /* Animations */
        @keyframes fadeInDown {
            from { opacity: 0; transform: translateY(-20px); }
            to { opacity: 1; transform: translateY(0); }
        }

        @keyframes pulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.5; transform: scale(1.5); }
        }

        @keyframes spin { to { transform: rotate(360deg); } }

        @keyframes float {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-10px); }
        }

        .fade-in {
            animation: fadeInDown 0.6s ease;
        }

        /* Error toast */
        .error-toast {
            position: fixed;
            top: 1.5rem;
            right: 1.5rem;
            padding: 1rem 1.5rem;
            background: rgba(239, 68, 68, 0.15);
            border: 1px solid rgba(239, 68, 68, 0.3);
            border-radius: 12px;
            color: #fca5a5;
            font-size: 0.85rem;
            backdrop-filter: blur(10px);
            z-index: 1000;
            display: none;
            animation: fadeInDown 0.3s ease;
        }

        /* Scrollbar */
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb {
            background: rgba(99, 102, 241, 0.3);
            border-radius: 3px;
        }
    </style>
</head>
<body>
    <div class="bg-grid"></div>

    <div class="container">
        <!-- Header -->
        <header class="header">
            <div class="header-badge">
                <span class="pulse"></span>
                RAG-Powered Decision Intelligence
            </div>
            <h1>🛰️ AI Launch Integration Advisor</h1>
            <p class="subtitle">Mission planning intelligence for small satellites — powered by NASA documentation &amp; Gemini 2.5 Flash</p>
            <div class="stats-bar">
                <div class="stat">📄 <span class="stat-value">4</span> NASA Documents</div>
                <div class="stat">🧩 <span class="stat-value">507</span> Knowledge Chunks</div>
                <div class="stat">🤖 <span class="stat-value">Gemini 2.5</span> Flash</div>
            </div>
        </header>

        <!-- Main -->
        <div class="main-grid">
            <!-- Input Panel -->
            <div class="card fade-in" style="animation-delay: 0.1s">
                <div class="card-title">
                    <div class="icon">📋</div>
                    Mission Parameters
                </div>
                <form id="missionForm">
                    <div class="form-group">
                        <label><span class="num">1</span> Payload Mass</label>
                        <input type="text" id="payload_mass" name="payload_mass" placeholder="e.g., 50 kg, 6U CubeSat ~12 kg" required>
                    </div>
                    <div class="form-group">
                        <label><span class="num">2</span> Orbit Type</label>
                        <select id="orbit_type" name="orbit_type" required>
                            <option value="" disabled selected>Select orbit type...</option>
                            <option value="LEO (Low Earth Orbit)">LEO (Low Earth Orbit)</option>
                            <option value="LEO (Sun-Synchronous)">LEO (Sun-Synchronous)</option>
                            <option value="MEO (Medium Earth Orbit)">MEO (Medium Earth Orbit)</option>
                            <option value="GEO (Geostationary)">GEO (Geostationary)</option>
                            <option value="GTO (Geostationary Transfer Orbit)">GTO (Geostationary Transfer Orbit)</option>
                            <option value="Polar Orbit">Polar Orbit</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label><span class="num">3</span> Power Requirement</label>
                        <input type="text" id="power_requirement" name="power_requirement" placeholder="e.g., 28V 100W, 50W peak" required>
                    </div>
                    <div class="form-group">
                        <label><span class="num">4</span> Deployment Type</label>
                        <select id="deployment_type" name="deployment_type" required>
                            <option value="" disabled selected>Select deployment method...</option>
                            <option value="CubeSat Deployer (P-POD, NRCSD)">CubeSat Deployer (P-POD, NRCSD)</option>
                            <option value="ESPA Ring Adapter">ESPA Ring Adapter</option>
                            <option value="Free-Flyer Separation">Free-Flyer Separation</option>
                            <option value="Hosted Payload">Hosted Payload</option>
                            <option value="Cluster Deployment">Cluster Deployment</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label><span class="num">5</span> Launch Timeline</label>
                        <input type="text" id="launch_timeline" name="launch_timeline" placeholder="e.g., Q3 2025, Within 12 months" required>
                    </div>
                    <div class="form-group">
                        <label><span class="num">6</span> Risk Tolerance</label>
                        <select id="risk_tolerance" name="risk_tolerance" required>
                            <option value="" disabled selected>Select risk tolerance...</option>
                            <option value="Low — mission-critical, zero tolerance">Low — Mission-Critical</option>
                            <option value="Medium — some flexibility, proven methods">Medium — Balanced</option>
                            <option value="High — accepts experimental approaches">High — Cost-Optimized</option>
                        </select>
                    </div>
                    <button type="submit" class="btn-submit" id="submitBtn">
                        <span class="spinner"></span>
                        <span class="btn-text">🚀 Generate Recommendation</span>
                        <span class="btn-loading-text">Analyzing with Gemini...</span>
                    </button>
                </form>
            </div>

            <!-- Result Panel -->
            <div class="card result-panel fade-in" style="animation-delay: 0.2s">
                <div class="card-title">
                    <div class="icon">🎯</div>
                    Integration Recommendation
                </div>

                <div class="result-placeholder" id="placeholder">
                    <div class="rocket">🚀</div>
                    <p>Enter your mission parameters and click <strong>Generate Recommendation</strong> to receive an AI-powered launch integration analysis.</p>
                </div>

                <div class="loading-state" id="loadingState">
                    <div class="loading-orbit">
                        <div class="ring"></div>
                        <div class="ring"></div>
                        <div class="core"></div>
                    </div>
                    <div class="loading-text">Analyzing Mission Parameters...</div>
                    <div class="loading-sub">Retrieving NASA documentation &amp; generating recommendation</div>
                </div>

                <div class="result-content" id="resultContent"></div>
                <div class="result-meta" id="resultMeta"></div>
            </div>
        </div>

        <footer class="footer">
            AI Launch Integration Advisor &mdash; Powered by NASA Launch Services Documentation &amp; Gemini 2.5 Flash<br>
            ⚠️ Recommendations should be reviewed by qualified mission integration engineers before action.
        </footer>
    </div>

    <div class="error-toast" id="errorToast"></div>

    <script>
        const form = document.getElementById('missionForm');
        const submitBtn = document.getElementById('submitBtn');
        const placeholder = document.getElementById('placeholder');
        const loadingState = document.getElementById('loadingState');
        const resultContent = document.getElementById('resultContent');
        const resultMeta = document.getElementById('resultMeta');
        const errorToast = document.getElementById('errorToast');

        form.addEventListener('submit', async (e) => {
            e.preventDefault();

            const formData = new FormData(form);
            const params = Object.fromEntries(formData.entries());

            // Validate all fields
            for (const [key, val] of Object.entries(params)) {
                if (!val || !val.trim()) {
                    showError('Please fill in all mission parameters.');
                    return;
                }
            }

            // UI: loading state
            submitBtn.classList.add('loading');
            submitBtn.disabled = true;
            placeholder.style.display = 'none';
            resultContent.classList.remove('visible');
            resultMeta.classList.remove('visible');
            loadingState.classList.add('visible');

            try {
                const startTime = Date.now();

                const res = await fetch('/api/analyze', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(params),
                });

                const data = await res.json();
                const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);

                if (data.error) {
                    showError(data.error);
                    resetUI();
                    return;
                }

                // Render result
                loadingState.classList.remove('visible');
                resultContent.innerHTML = formatMarkdown(data.recommendation);
                resultContent.classList.add('visible');

                resultMeta.innerHTML = `
                    <span>⏱️ ${elapsed}s</span>
                    <span>📄 ${data.chunks_used || 5} sources used</span>
                    <span>🤖 Gemini 2.5 Flash</span>
                `;
                resultMeta.classList.add('visible');

            } catch (err) {
                showError('Connection error. Please ensure the server is running.');
                resetUI();
            } finally {
                submitBtn.classList.remove('loading');
                submitBtn.disabled = false;
            }
        });

        function resetUI() {
            loadingState.classList.remove('visible');
            placeholder.style.display = 'flex';
        }

        function showError(msg) {
            errorToast.textContent = '❌ ' + msg;
            errorToast.style.display = 'block';
            setTimeout(() => { errorToast.style.display = 'none'; }, 5000);
        }

        function formatMarkdown(text) {
            // Basic markdown → HTML conversion
            let html = text
                // Headers
                .replace(/^### (.+)$/gm, '<h3>$1</h3>')
                .replace(/^## (.+)$/gm, '<h2>$1</h2>')
                .replace(/^# (.+)$/gm, '<h1>$1</h1>')
                // Bold
                .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
                // Italic
                .replace(/\*(.+?)\*/g, '<em>$1</em>')
                // Inline code
                .replace(/`([^`]+)`/g, '<code>$1</code>')
                // Unordered lists
                .replace(/^\* (.+)$/gm, '<li>$1</li>')
                .replace(/^- (.+)$/gm, '<li>$1</li>')
                // Numbered lists
                .replace(/^\d+\. (.+)$/gm, '<li>$1</li>')
                // Paragraphs
                .replace(/\n\n/g, '</p><p>')
                // Line breaks
                .replace(/\n/g, '<br>');

            // Wrap consecutive <li> in <ul>
            html = html.replace(/(<li>.*?<\/li>)(?:<br>)?/gs, (match) => {
                return '<ul>' + match.replace(/<br>/g, '') + '</ul>';
            });

            // Clean up nested <ul>
            html = html.replace(/<\/ul>\s*<ul>/g, '');

            return '<p>' + html + '</p>';
        }
    </script>
</body>
</html>'''


@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No data provided"}), 400

        required_fields = ['payload_mass', 'orbit_type', 'power_requirement',
                           'deployment_type', 'launch_timeline', 'risk_tolerance']

        for field in required_fields:
            if field not in data or not data[field].strip():
                return jsonify({"error": f"Missing required field: {field}"}), 400

        mission_params = {
            "payload_mass": data["payload_mass"],
            "orbit_type": data["orbit_type"],
            "power_requirement": data["power_requirement"],
            "deployment_type": data["deployment_type"],
            "launch_timeline": data["launch_timeline"],
            "risk_tolerance": data["risk_tolerance"],
        }

        pipe = get_pipeline()
        recommendation = pipe.run(mission_params)

        return jsonify({
            "recommendation": recommendation,
            "chunks_used": pipe.top_k,
            "status": "success",
        })

    except Exception as e:
        logger.error(f"Analysis error: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  🚀 AI Launch Integration Advisor — Web UI")
    print("  📡 http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
