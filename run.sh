#!/bin/bash
cd "$(dirname "$0")"
echo "📈 Starting US Stock Market Dashboard..."
echo "   → Open http://localhost:8501 in your browser"
echo ""
streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
