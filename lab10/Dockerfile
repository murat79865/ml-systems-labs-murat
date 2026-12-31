# Optional container for the Lab 10 service (build from the lab10 folder):
#   docker build -t fashion-mnist-api .   &&   docker run -p 8000:8000 fashion-mnist-api
FROM python:3.11.8-slim
WORKDIR /srv
COPY requirements-ci.txt .
RUN pip install --no-cache-dir -r requirements-ci.txt
COPY app/ app/
COPY model/ model/
ENV LAB10_LOG_DIR=/srv/logs
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
