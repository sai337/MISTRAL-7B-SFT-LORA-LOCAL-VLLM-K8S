FROM python:3.11-slim
WORKDIR /app
COPY requirements-gateway.txt /app/requirements-gateway.txt
RUN pip install --no-cache-dir -r /app/requirements-gateway.txt
COPY . /app
ENV PYTHONPATH=/app
EXPOSE 9000
CMD ["uvicorn","services.gateway.app.main:app","--host","0.0.0.0","--port","9000"]
