FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY code/ code/
COPY output/lgbm_model.txt output/model_config.pkl output/

EXPOSE 8000
CMD ["uvicorn", "api:app", "--app-dir", "code", "--host", "0.0.0.0", "--port", "8000"]