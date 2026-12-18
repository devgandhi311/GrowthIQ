FROM python:3.13-slim

WORKDIR /app

COPY requirements-runtime.txt .

RUN pip install --no-cache-dir -r requirements-runtime.txt

COPY src/ ./src/
COPY api/ ./api/
COPY dashboard/ ./dashboard/

EXPOSE 8000 8501

CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0"]