@echo off
setlocal
cd /d "%~dp0"
title Offline RAG Assistant V1.0
chcp 65001 >nul
if not defined RAG_RERANK_DIR if exist "%~d0\Codex插件\Offline-RAG\bge-reranker-base\model_quantized.onnx" set "RAG_RERANK_DIR=%~d0\Codex插件\Offline-RAG\bge-reranker-base"
set "PYTHONIOENCODING=utf-8"
set "OLLAMA_BASE=http://127.0.0.1:11434"
echo Offline RAG Assistant V1.0
echo http://127.0.0.1:5030
echo Keep Ollama running. Press Ctrl+C to stop the local server.
python -X utf8 app.py --host 127.0.0.1 --port 5030
pause
